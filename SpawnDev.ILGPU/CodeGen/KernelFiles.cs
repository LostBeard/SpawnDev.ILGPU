using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

namespace SpawnDev.ILGPU;

/// <summary>
/// The files of a kernel store on the desktop (<see cref="CudaKernelStore"/>, <see cref="OpenCLKernelStore"/>): one file per kernel, in one group
/// folder for all kernels that go out of date together. Writes run one at a time on a background thread. Another process may use the same files.
/// </summary>
/// <param name="folderName">The store's folder in <c>SpawnDev.ILGPU</c> in the user's local application data.</param>
/// <param name="groupPrefix">How the names of the group folders begin.</param>
/// <param name="extension">The extension of the files, with the dot.</param>
/// <param name="magic">The first bytes of every file. Raise the number in it when the layout changes.</param>
internal sealed class KernelFiles(string folderName, string groupPrefix, string extension, string magic)
{
    private const int HashBytes = 32;
    private readonly byte[] _magic = Encoding.ASCII.GetBytes(magic);
    private readonly object _sync = new();
    private readonly Dictionary<string, long> _knownBytes = new(StringComparer.OrdinalIgnoreCase);   // writing thread only
    private readonly HashSet<string> _groups = new(StringComparer.OrdinalIgnoreCase);
    private Task _writes = Task.CompletedTask;
    private string? _directory;
    private bool _exitHooked;
    private int _hits, _misses, _saved, _failures;

    public string Directory
    {
        get => _directory ??= Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData, Environment.SpecialFolderOption.DoNotVerify),
            "SpawnDev.ILGPU", folderName);
        set => _directory = Path.GetFullPath(value ?? throw new ArgumentNullException(nameof(value)));
    }

    /// <summary>The most bytes one group may take; past it the files unused for the longest time are deleted.</summary>
    public long MaxBytes { get; set; } = 512L * 1024 * 1024;

    /// <summary>A group this process does not use is deleted when nobody has used it for this long.</summary>
    public TimeSpan OtherGroupsMaxAge { get; set; } = TimeSpan.FromDays(30);

    public int Hits => Volatile.Read(ref _hits);
    public int Misses => Volatile.Read(ref _misses);
    public int Saved => Volatile.Read(ref _saved);
    public int Failures => Volatile.Read(ref _failures);
    public string? LastFailure { get; set; }

    public void CountHit() => Interlocked.Increment(ref _hits);
    public void CountMiss() => Interlocked.Increment(ref _misses);
    public void CountSaved() => Interlocked.Increment(ref _saved);
    /// <summary>A file that was found was of no use after all.</summary>
    public void HitWasMiss() { Interlocked.Decrement(ref _hits); Interlocked.Increment(ref _misses); }
    public void NoteFailure(string what) { LastFailure = what; Interlocked.Increment(ref _failures); }
    public void ResetCounters() { _hits = _misses = _saved = _failures = 0; LastFailure = null; }

    /// <summary>Tests: runs on the writing thread before each write.</summary>
    public Action? BeforeWrite { get; set; }

    public static string ShortHash(string text) => Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(text)), 0, 16).ToLowerInvariant();

    /// <summary>The folder of the group with this name.</summary>
    public string GroupFolder(string name)
    {
        var folder = Path.Combine(Directory, groupPrefix + name);
        lock (_groups) _groups.Add(folder);
        return folder;
    }

    /// <summary>The file for this key in a group folder.</summary>
    public string FileOf(string groupFolder, string key) => Path.Combine(groupFolder, ShortHash(key) + extension);

    // ---- a file: magic, SHA-256 of the rest, then the rest ----

    public byte[] Seal(ReadOnlySpan<byte> content)
    {
        var file = new byte[_magic.Length + HashBytes + content.Length];
        _magic.CopyTo(file, 0);
        SHA256.HashData(content, file.AsSpan(_magic.Length, HashBytes));
        content.CopyTo(file.AsSpan(_magic.Length + HashBytes));
        return file;
    }

    /// <summary>What <see cref="Seal"/> was given. Null for a file that is cut short, damaged, or of another layout.</summary>
    public MemoryStream? Open(byte[] file)
    {
        int start = _magic.Length + HashBytes;
        if (file.Length < start || !file.AsSpan(0, _magic.Length).SequenceEqual(_magic)) return null;
        if (!SHA256.HashData(file.AsSpan(start)).AsSpan().SequenceEqual(file.AsSpan(_magic.Length, HashBytes))) return null;
        return new MemoryStream(file, start, file.Length - start, writable: false);
    }

    /// <summary>Reads a file in a way that lets another process replace it meanwhile.</summary>
    public static byte[] ReadFile(string path)
    {
        using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        var content = new byte[file.Length];
        file.ReadExactly(content);
        return content;
    }

    /// <summary>Another process may read the file at any time: write beside it, then replace it in one step.</summary>
    public void WriteFile(string path, byte[] content)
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

    /// <summary>The file time is the last use, to the day: a write per kernel and start would cost more than it tells.</summary>
    public void MarkUsed(string path)
    {
        if (DateTime.UtcNow - File.GetLastWriteTimeUtc(path) < TimeSpan.FromDays(1)) return;
        Enqueue(() => File.SetLastWriteTimeUtc(path, DateTime.UtcNow));
    }

    // ---- the writing thread ----

    /// <summary>Runs the action after all earlier ones, one at a time, off the caller's thread.</summary>
    public void Enqueue(Action action)
    {
        lock (_sync)
        {
            if (!_exitHooked)
            {
                _exitHooked = true;
                // a short program ends right after its last kernel: give the writes a moment, never hold the exit up for long
                AppDomain.CurrentDomain.ProcessExit += (_, _) => { try { FlushAsync().Wait(2000); } catch { } };
                _writes = _writes.ContinueWith(_ => RemoveOldGroups(), TaskScheduler.Default);
            }
            _writes = _writes.ContinueWith(_ =>
            {
                try { BeforeWrite?.Invoke(); action(); }
                catch (Exception e) { NoteFailure($"writing: {e.GetType().Name}: {e.Message}"); }
            }, TaskScheduler.Default);
        }
    }

    /// <summary>Waits until everything asked for so far is on disk.</summary>
    public Task FlushAsync() { lock (_sync) return _writes; }

    /// <summary>Deletes every group, after the writes in progress.</summary>
    public async Task ClearAsync()
    {
        await FlushAsync().ConfigureAwait(false);
        foreach (var folder in GroupFolders()) DeleteGroup(folder);
    }

    private IEnumerable<string> GroupFolders() =>
        System.IO.Directory.Exists(Directory) ? System.IO.Directory.GetDirectories(Directory, groupPrefix + "*") : [];

    /// <summary>Counts what this process wrote; at the limit it measures the folder and deletes the longest unused files down to 80 %.</summary>
    private void Trim(string folder, int added)
    {
        long known = _knownBytes.TryGetValue(folder, out long before) ? before + added : Measure(folder);
        if (known > MaxBytes)
        {
            var files = new List<FileInfo>(new DirectoryInfo(folder).EnumerateFiles("*" + extension));
            files.Sort(static (a, b) => a.LastWriteTimeUtc.CompareTo(b.LastWriteTimeUtc));
            known = 0;
            foreach (var file in files) known += file.Length;
            foreach (var file in files)
            {
                if (known <= MaxBytes / 5 * 4) break;
                try { long length = file.Length; file.Delete(); known -= length; } catch (IOException) { /* in use: next time */ }
            }
        }
        _knownBytes[folder] = known;
    }

    private long Measure(string folder)
    {
        long total = 0;
        foreach (var file in new DirectoryInfo(folder).EnumerateFiles("*" + extension)) total += file.Length;
        return total;
    }

    /// <summary>A library or driver update leaves its predecessor's folder behind: delete those nobody has used for a long time.</summary>
    private void RemoveOldGroups()
    {
        try
        {
            foreach (var folder in GroupFolders())
            {
                lock (_groups) if (_groups.Contains(folder)) continue;
                var newest = System.IO.Directory.GetLastWriteTimeUtc(folder);
                foreach (var file in new DirectoryInfo(folder).EnumerateFiles())
                    if (file.LastWriteTimeUtc > newest) newest = file.LastWriteTimeUtc;
                if (DateTime.UtcNow - newest > OtherGroupsMaxAge) DeleteGroup(folder);
            }
        }
        catch (Exception e) { NoteFailure($"removing old kernels: {e.GetType().Name}: {e.Message}"); }
    }

    /// <summary>Deletes only the files this class writes, then the folder if nothing else is in it.</summary>
    private void DeleteGroup(string folder)
    {
        foreach (var pattern in new[] { "*" + extension, "*.tmp" })
            foreach (var file in System.IO.Directory.GetFiles(folder, pattern))
                try { File.Delete(file); } catch (IOException) { /* another process reads it */ } catch (UnauthorizedAccessException) { }
        try { System.IO.Directory.Delete(folder, recursive: false); } catch (IOException) { /* not empty */ }
        Enqueue(() => _knownBytes.Remove(folder));
    }
}
