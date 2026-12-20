using System.Diagnostics;
using SpawnDev.ILGPU.Precompiler;
using SpawnDev.UnitTesting;

/// <summary>The precompiler tool's temp folders: a run deletes those of ended runs and leaves every other folder alone.</summary>
public class PrecompileWorkFolderTests
{
    [TestMethod]
    public Task Create_DeletesOnlyTheFoldersOfEndedRuns()
    {
        if (!OperatingSystem.IsWindows()) throw new UnsupportedTestException("Elsewhere a run deletes its own folder.");
        int ended;
        using (var p = Process.Start(new ProcessStartInfo("cmd.exe", "/c exit") { CreateNoWindow = true, UseShellExecute = false })!) { p.WaitForExit(); ended = p.Id; }
        using var running = Process.Start(new ProcessStartInfo("cmd.exe", "/c pause") { CreateNoWindow = true, UseShellExecute = false, RedirectStandardInput = true, RedirectStandardOutput = true })!;
        var root = Path.Combine(Path.GetTempPath(), "precompile-work-folder-test-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            string Folder(string name, TimeSpan age)
            {
                var path = Path.Combine(root, name);
                Directory.CreateDirectory(path);
                File.WriteAllText(Path.Combine(path, "library.dll"), "x");
                Directory.SetCreationTimeUtc(path, DateTime.UtcNow - age);
                return path;
            }
            string Id() => Guid.NewGuid().ToString("N");
            var old = TimeSpan.FromHours(2);
            var gone = new[]
            {
                Folder($"{PrecompileWorkFolder.Prefix}{ended}-{Id()}", TimeSpan.Zero),
                Folder($"{PrecompileWorkFolder.Prefix}{Environment.ProcessId}-{Id()}", old),
                Folder(PrecompileWorkFolder.Prefix + Id(), old),
            };
            var locked = Folder($"{PrecompileWorkFolder.Prefix}{ended}-{Id()}", old);
            var kept = new[]
            {
                locked,
                Folder($"{PrecompileWorkFolder.Prefix}{running.Id}-{Id()}", old),
                Folder(PrecompileWorkFolder.Prefix + Id(), TimeSpan.Zero),
                Folder("someone-elses-" + Id(), old),
            };
            string mine;
            using (File.Open(Path.Combine(locked, "library.dll"), FileMode.Open, FileAccess.Read, FileShare.Read))
                mine = PrecompileWorkFolder.Create(root);

            if (!Directory.Exists(mine)) throw new Exception("Create returned a folder that does not exist: " + mine);
            foreach (var f in gone) if (Directory.Exists(f)) throw new Exception("An ended run's folder was kept: " + f);
            foreach (var f in kept) if (!File.Exists(Path.Combine(f, "library.dll"))) throw new Exception("Deleted a folder it must keep: " + f);
        }
        finally
        {
            running.Kill(entireProcessTree: true);
            Directory.Delete(root, recursive: true);
        }
        return Task.CompletedTask;
    }
}
