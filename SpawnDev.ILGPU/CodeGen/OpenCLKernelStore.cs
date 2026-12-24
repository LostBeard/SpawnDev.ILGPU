using System;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using ILGPU.Runtime.OpenCL;

namespace SpawnDev.ILGPU;

/// <summary>
/// Keeps the programs an OpenCL driver has built on disk, so the next start of a program loads them instead of building them again. OFF by
/// default: set <see cref="Enabled"/> before the accelerator is created. Desktop only (a no-op in a browser). For drivers that keep nothing
/// themselves, such as Intel's on Windows.
/// </summary>
/// <remarks>
/// One file per kernel, in the user's local application data. The key is all the driver builds from: the complete OpenCL C source and the
/// build options, in a folder for the device and the version of its driver. So nothing stored can be out of date, and every kernel is stored,
/// those with a <c>SpecializedValue</c> parameter too. A binary the driver refuses is built again and replaced.
/// <para>ILGPU still generates the source in every start. <see cref="BuildTime"/> tells how much of a start is the driver's part.</para>
/// </remarks>
public static class OpenCLKernelStore
{
    private const int HashBytes = 32;
    private static readonly KernelFiles s_files = new("opencl-kernels", "driver-", ".clk", "SDOCL001");
    private static readonly Store s_store = new();
    private static readonly ConditionalWeakTable<CLDevice, string> s_groups = new();
    private static long s_buildTicks;

    /// <summary>Whether OpenCL programs are read from and written to the store. Default off. Affects kernels loaded from now on.</summary>
    public static bool Enabled
    {
        get => ReferenceEquals(CLKernel.ProgramStore, s_store);
        set
        {
            if (value && !OperatingSystem.IsBrowser()) CLKernel.ProgramStore = s_store;
            else if (Enabled) CLKernel.ProgramStore = null;
        }
    }

    /// <summary>The folder that holds the store: by default <c>SpawnDev.ILGPU/opencl-kernels</c> in the user's local application data.
    /// Each device and driver version uses its own folder in it.</summary>
    public static string Directory { get => s_files.Directory; set => s_files.Directory = value; }

    /// <summary>The most bytes the kernels of one device may take on disk; past it the ones unused for the longest time are deleted.</summary>
    public static long MaxBytes { get => s_files.MaxBytes; set => s_files.MaxBytes = value; }

    /// <summary>A folder of another device or driver version that no program has used for this long is deleted.</summary>
    public static TimeSpan OtherDriversMaxAge { get => s_files.OtherGroupsMaxAge; set => s_files.OtherGroupsMaxAge = value; }

    /// <summary>Kernels taken from the store in this process.</summary>
    public static int Hits => s_files.Hits;
    /// <summary>Kernels looked up and built by the driver instead.</summary>
    public static int Misses => s_files.Misses;
    /// <summary>Kernels written in this process.</summary>
    public static int Saved => s_files.Saved;
    /// <summary>Reads and writes that failed, and binaries the driver refused (the kernel was built as without a store). See <see cref="LastFailure"/>.</summary>
    public static int Failures => s_files.Failures;
    /// <summary>What the last failure was.</summary>
    public static string? LastFailure => s_files.LastFailure;
    /// <summary>The time the driver took to build the kernels that were not in the store, all threads together.</summary>
    public static TimeSpan BuildTime => TimeSpan.FromTicks(Interlocked.Read(ref s_buildTicks));

    /// <summary>Waits until every kernel built so far is on disk (writes run on a background thread).</summary>
    public static Task FlushAsync() => s_files.FlushAsync();

    /// <summary>Deletes every stored kernel, of all devices and drivers, after the writes in progress.</summary>
    public static Task ClearAsync() => s_files.ClearAsync();

    /// <summary>The folder for a device and its driver.</summary>
    internal static string DriverDirectory(CLDevice device) => s_files.GroupFolder(s_groups.GetValue(device, static d => KernelFiles.ShortHash(
        $"{d.PlatformName}\n{d.PlatformVersion}\n{d.VendorName}\n{d.Name}\n{d.DeviceVersion}\n{d.DriverVersion}\n{IntPtr.Size}")));

    private static string KeyOf(string source, string options) => options + "\n" + source;

    /// <summary>The file the program of this source is kept in.</summary>
    internal static string FileOf(CLDevice device, string source, string options) => s_files.FileOf(DriverDirectory(device), KeyOf(source, options));

    /// <summary>A file: the whole hash of the key (the name has half of it), then the binary.</summary>
    internal static byte[] Write(string source, string options, byte[] binary)
    {
        var content = new byte[HashBytes + binary.Length];
        SHA256.HashData(Encoding.UTF8.GetBytes(KeyOf(source, options)), content);
        binary.CopyTo(content, HashBytes);
        return s_files.Seal(content);
    }

    /// <summary>The binary, or null for a file that is damaged or belongs to another source.</summary>
    internal static byte[]? Read(string source, string options, byte[] file)
    {
        if (s_files.Open(file) is not { } stream) return null;
        var content = stream.ToArray();
        return content.Length > HashBytes && content.AsSpan(0, HashBytes).SequenceEqual(SHA256.HashData(Encoding.UTF8.GetBytes(KeyOf(source, options))))
            ? content[HashBytes..]
            : null;
    }

    private sealed class Store : ICLProgramStore
    {
        public byte[]? TryLoad(CLDevice device, string source, string options)
        {
            string? path = null;
            try
            {
                path = FileOf(device, source, options);
                if (System.IO.File.Exists(path) && Read(source, options, KernelFiles.ReadFile(path)) is { } binary)
                {
                    s_files.CountHit();
                    s_files.MarkUsed(path);
                    return binary;
                }
            }
            catch (Exception e) { s_files.NoteFailure($"reading {path}: {e.GetType().Name}: {e.Message}"); }
            s_files.CountMiss();
            return null;
        }

        public void Save(CLDevice device, string source, string options, byte[] binary, TimeSpan buildTime, bool wasRefused)
        {
            try
            {
                Interlocked.Add(ref s_buildTicks, buildTime.Ticks);
                var path = FileOf(device, source, options);
                if (wasRefused)
                {
                    s_files.HitWasMiss();
                    s_files.NoteFailure($"the driver refused {path}");
                }
                s_files.Enqueue(() =>
                {
                    s_files.WriteFile(path, Write(source, options, binary));
                    s_files.CountSaved();
                });
            }
            catch (Exception e) { s_files.NoteFailure($"saving: {e.GetType().Name}: {e.Message}"); }
        }
    }

    /// <summary>Tests: runs on the writing thread before each write.</summary>
    internal static Action? BeforeWrite { get => s_files.BeforeWrite; set => s_files.BeforeWrite = value; }

    /// <summary>Tests: set the counters back.</summary>
    internal static void ResetCounters() { s_files.ResetCounters(); Interlocked.Exchange(ref s_buildTicks, 0); }
}
