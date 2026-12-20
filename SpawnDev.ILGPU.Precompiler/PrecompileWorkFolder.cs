using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;

namespace SpawnDev.ILGPU.Precompiler;

/// <summary>
/// The temp folder an embedding run loads its copy of the assembly from. On Windows the loaded copy stays locked until the
/// process exits, so a run cannot delete its own folder: each run deletes the folders of the runs that have ended. Without
/// that every Embedded / Both build left its assembly behind (3,024 folders, 16 GB on one machine, 2026-12-20).
/// Also compiled into SpawnDev.ILGPU.DemoConsole, which tests it.
/// </summary>
internal static class PrecompileWorkFolder
{
    internal const string Prefix = "spawndev-precompile-";

    /// <summary>The age at which a folder without a process id in its name (made before 5.4.90) counts as left behind.</summary>
    internal static readonly TimeSpan UnownedAge = TimeSpan.FromHours(1);

    /// <summary>Deletes the folders of ended runs in <paramref name="root"/> and creates this run's own.</summary>
    internal static string Create(string root)
    {
        // elsewhere a loaded file can be deleted, so a run removes its own folder; and process ids there can belong to another
        // container that shares the temp folder
        if (OperatingSystem.IsWindows()) DeleteLeftBehind(root);
        var path = Path.Combine(root, $"{Prefix}{Environment.ProcessId}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(path);
        return path;
    }

    internal static void DeleteLeftBehind(string root)
    {
        string[] folders;
        try { folders = Directory.GetDirectories(root, Prefix + "*"); }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { return; }
        foreach (var folder in folders)
        {
            // locked, or another run is deleting it right now: a later run takes it
            try { if (IsLeftBehind(folder)) Directory.Delete(folder, recursive: true); }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        }
    }

    static bool IsLeftBehind(string folder)
    {
        var name = Path.GetFileName(folder).AsSpan(Prefix.Length);
        int dash = name.IndexOf('-');
        if (dash > 0 && int.TryParse(name[..dash], NumberStyles.None, CultureInfo.InvariantCulture, out int owner))
            return owner == Environment.ProcessId || !IsRunning(owner); // this run has not made its folder yet: an earlier process had its id
        return DateTime.UtcNow - Directory.GetCreationTimeUtc(folder) > UnownedAge;
    }

    static bool IsRunning(int processId)
    {
        try { using var process = Process.GetProcessById(processId); return true; }
        catch (ArgumentException) { return false; }
    }
}
