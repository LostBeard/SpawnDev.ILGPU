using System.Diagnostics;
using System.Reflection;
using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Backends.EntryPoints;
using ILGPU.Backends.OpenCL;
using ILGPU.Runtime;
using ILGPU.Runtime.OpenCL;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;

/// <summary>
/// <see cref="OpenCLKernelStore"/>: a program the driver built in one start is loaded in the next one. The key is the source, so the source of a
/// kernel must not depend on what was compiled before it. A "start" is a new context and accelerator here.
/// Every test uses a folder of its own and leaves the store off, as it was.
/// </summary>
public class OpenCLKernelStoreTests
{
    const int GroupSize = 64, Groups = 5, N = GroupSize * Groups;

    struct Pair { public float A; public int B; }
    struct Nested { public Pair First; public long Second; }

    static void ScaleKernel(Index1D i, ArrayView<float> data, ArrayView<float> output, float scale) => output[i] = data[i] * scale + 0.25f;

    static void MathKernel(Index1D i, ArrayView<float> data, ArrayView<float> output, float scale) => output[i] = XMath.Sin(data[i]) * scale + XMath.Exp(-data[i] * data[i]);

    // functions of their own in the source, with struct types only they use
    [MethodImpl(MethodImplOptions.NoInlining)]
    static Pair MakePair(float a, int b) => new() { A = a * 2f, B = b + 1 };

    [MethodImpl(MethodImplOptions.NoInlining)]
    static Nested MakeNested(float a, int b) => new() { First = MakePair(a, b), Second = b * 3L };

    static void StructKernel(Index1D i, ArrayView<float> data, ArrayView<float> output, float scale)
    {
        var nested = MakeNested(data[i], i);
        var pair = MakePair(scale, (int)nested.Second);
        output[i] = nested.First.A + nested.First.B + pair.A + pair.B;
    }

    static void SpecializedKernel(Index1D i, ArrayView<float> data, ArrayView<float> output, SpecializedValue<int> factor) => output[i] = data[i] * factor;

    static void SharedKernel(ArrayView<float> data, ArrayView<float> output, float scale)
    {
        var shared = SharedMemory.Allocate<float>(GroupSize);
        int t = Group.IdxX, g = Grid.GlobalIndex.X;
        shared[t] = data[g] * scale;
        Group.Barrier();
        output[g] = shared[(t + 1) % GroupSize] + t;
    }

    static readonly string[] Kernels = [nameof(ScaleKernel), nameof(MathKernel), nameof(StructKernel), nameof(SpecializedKernel), nameof(SharedKernel)];

    static MethodInfo Kernel(string name) => typeof(OpenCLKernelStoreTests).GetMethod(name, BindingFlags.NonPublic | BindingFlags.Static)!;

    /// <summary>One start of a program: its context and accelerator.</summary>
    sealed class Start : IDisposable
    {
        public readonly Context Context;
        public readonly CLAccelerator Accelerator;

        public Start()
        {
            Context = Context.Create(b => b.OpenCL().EnableAlgorithms());
            if (Context.GetCLDevices().Count == 0) { Context.Dispose(); throw new UnsupportedTestException("No OpenCL devices found"); }
            Accelerator = Context.CreateCLAccelerator(0);
        }

        public string Source(string name) => ((CLCompiledKernel)Accelerator.CompileKernel(name == nameof(SharedKernel)
            ? EntryPointDescription.FromExplicitlyGroupedKernel(Kernel(name))
            : EntryPointDescription.FromImplicitlyGroupedKernel(Kernel(name)))).Source;

        public async Task<float[]> RunAsync(string name)
        {
            var data = new float[N];
            for (int i = 0; i < N; i++) data[i] = i * 0.37f - 40f;
            using var input = Accelerator.Allocate1D(data);
            using var output = Accelerator.Allocate1D<float>(N);
            const float scale = 1.75f;
            switch (name)
            {
                case nameof(SharedKernel):
                    Accelerator.LoadStreamKernel<ArrayView<float>, ArrayView<float>, float>(SharedKernel)(new KernelConfig(Groups, GroupSize), input.View, output.View, scale);
                    break;
                case nameof(SpecializedKernel):
                    Accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, SpecializedValue<int>>(SpecializedKernel)(
                        N, input.View, output.View, SpecializedValue.New(3));
                    break;
                default:
                    Accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, float>(
                        Kernel(name).CreateDelegate<Action<Index1D, ArrayView<float>, ArrayView<float>, float>>())(N, input.View, output.View, scale);
                    break;
            }
            await Accelerator.SynchronizeAsync();
            return await output.CopyToHostAsync<float>();
        }

        public void Dispose() { Accelerator.Dispose(); Context.Dispose(); }
    }

    static async Task WithStoreAsync(Func<Task> test)
    {
        var folder = Path.Combine(Path.GetTempPath(), "SpawnDev.ILGPU.OpenCLKernelStoreTests", Guid.NewGuid().ToString("N"));
        var (oldFolder, oldMax) = (OpenCLKernelStore.Directory, OpenCLKernelStore.MaxBytes);
        try
        {
            OpenCLKernelStore.Directory = folder;
            OpenCLKernelStore.ResetCounters();
            OpenCLKernelStore.Enabled = true;
            await test();
        }
        finally
        {
            OpenCLKernelStore.Enabled = false;
            await OpenCLKernelStore.ClearAsync();
            (OpenCLKernelStore.Directory, OpenCLKernelStore.MaxBytes) = (oldFolder, oldMax);
            if (Directory.Exists(folder)) Directory.Delete(folder, recursive: true);
        }
    }

    static string[] Files() => Directory.Exists(OpenCLKernelStore.Directory) ? Directory.GetFiles(OpenCLKernelStore.Directory, "*", SearchOption.AllDirectories) : [];

    static void Check(bool ok, string what)
    {
        if (!ok) throw new Exception($"{what} [hits {OpenCLKernelStore.Hits}, misses {OpenCLKernelStore.Misses}, saved {OpenCLKernelStore.Saved}, " +
            $"failures {OpenCLKernelStore.Failures}, files {Files().Length}, last: {OpenCLKernelStore.LastFailure ?? "-"}]");
    }

    static void CheckSame(float[] want, float[] got, string what)
    {
        for (int i = 0; i < want.Length; i++)
            if (BitConverter.SingleToInt32Bits(want[i]) != BitConverter.SingleToInt32Bits(got[i])) throw new Exception($"{what}: [{i}] is {got[i]}, expected {want[i]}");
    }

    [TestMethod]
    public void OpenCLKernelStore_Source_DoesNotDependOnWhatWasCompiledBefore()
    {
        var sources = new Dictionary<string, string>();
        using (var start = new Start()) foreach (var name in Kernels) sources[name] = start.Source(name);
        using (var start = new Start())
            foreach (var name in Kernels.Reverse())
            {
                var again = start.Source(name);
                if (again.Contains('\u0001')) throw new Exception($"{name}: a name was not numbered");
                if (again != sources[name]) throw new Exception($"{name}: another source in another order\n{sources[name]}\n----\n{again}");
            }
        if (!sources[nameof(StructKernel)].Contains(nameof(MakeNested))) throw new Exception("the test kernel has no function of its own any more");
    }

    [TestMethod]
    public async Task OpenCLKernelStore_SecondStart_LoadsEveryKernelWithoutBuilding()
    {
        var want = new Dictionary<string, float[]>();
        using (var plain = new Start())
            foreach (var name in Kernels) want[name] = await plain.RunAsync(name);

        await WithStoreAsync(async () =>
        {
            using (var start = new Start())
                foreach (var name in Kernels) CheckSame(want[name], await start.RunAsync(name), $"first start, {name}");
            await OpenCLKernelStore.FlushAsync();
            int misses = OpenCLKernelStore.Misses;
            var built = OpenCLKernelStore.BuildTime;
            Check(misses >= Kernels.Length && OpenCLKernelStore.Saved == misses && built > TimeSpan.Zero, "after the first start");

            int hits = OpenCLKernelStore.Hits;
            using (var start = new Start())
                foreach (var name in Kernels.Reverse()) CheckSame(want[name], await start.RunAsync(name), $"second start, {name}");
            Check(OpenCLKernelStore.Misses == misses && OpenCLKernelStore.Hits - hits >= Kernels.Length && OpenCLKernelStore.BuildTime == built
                && OpenCLKernelStore.Failures == 0, "after the second start");
            Console.WriteLine($"[report] {misses} programs built in {built.TotalMilliseconds:F1} ms, then loaded");
        });
    }

    /// <summary>One real start of a program with the store in <paramref name="folder"/>, for the test below.</summary>
    public static async Task<int> StartOnceAsync(string folder, bool backward)
    {
        OpenCLKernelStore.Directory = folder;
        OpenCLKernelStore.BeforeWrite = static () => Thread.Sleep(50);   // so that writes are pending when the program ends
        OpenCLKernelStore.Enabled = true;
        using var start = new Start();
        var results = new SortedDictionary<string, string>(StringComparer.Ordinal);
        foreach (var name in backward ? Kernels.Reverse() : Kernels)
            results[name] = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(System.Runtime.InteropServices.MemoryMarshal.AsBytes<float>(await start.RunAsync(name))), 0, 8);
        // a library kernel: generic, with a struct body
        using var numbers = start.Accelerator.Allocate1D(Enumerable.Range(1, 1000).ToArray());
        int sum = start.Accelerator.Reduce<int, AddInt32>(start.Accelerator.DefaultStream, numbers.View);
        Console.WriteLine($"opencl-store hits={OpenCLKernelStore.Hits} misses={OpenCLKernelStore.Misses} failures={OpenCLKernelStore.Failures} " +
            $"results={string.Join(",", results.Values)},{sum} last={OpenCLKernelStore.LastFailure ?? "-"}");
        return 0;
    }

    static async Task<(int Hits, int Misses, int Failures, string Results)> StartProcessAsync(string folder, string order)
    {
        var program = Environment.ProcessPath!;
        var info = new ProcessStartInfo(program) { CreateNoWindow = true, UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true };
        if (Path.GetFileNameWithoutExtension(program).Equals("dotnet", StringComparison.OrdinalIgnoreCase))
            info.ArgumentList.Add(typeof(OpenCLKernelStoreTests).Assembly.Location);
        foreach (var argument in new[] { "opencl-kernel-store-start", folder, order }) info.ArgumentList.Add(argument);
        using var process = Process.Start(info)!;
        var (output, errors) = (process.StandardOutput.ReadToEndAsync(), process.StandardError.ReadToEndAsync());
        using var limit = new CancellationTokenSource(TimeSpan.FromSeconds(20));
        try { await process.WaitForExitAsync(limit.Token); }
        catch (OperationCanceledException) { process.Kill(); throw new Exception($"the started program did not end: {await output} {await errors}"); }
        var text = await output;
        var m = System.Text.RegularExpressions.Regex.Match(text, @"opencl-store hits=(\d+) misses=(\d+) failures=(\d+) results=(\S+)");
        if (!m.Success) throw new Exception($"the started program said: {text} {await errors}");
        return (int.Parse(m.Groups[1].Value), int.Parse(m.Groups[2].Value), int.Parse(m.Groups[3].Value), m.Groups[4].Value);
    }

    [TestMethod]
    public async Task OpenCLKernelStore_NextProcess_LoadsEveryKernelInAnyOrder()
    {
        using (new Start()) { }   // skips without an OpenCL device
        var folder = Path.Combine(Path.GetTempPath(), "SpawnDev.ILGPU.OpenCLKernelStoreTests", Guid.NewGuid().ToString("N"));
        try
        {
            var first = await StartProcessAsync(folder, "forward");
            var second = await StartProcessAsync(folder, "backward");
            if (first.Misses <= Kernels.Length || first.Failures != 0) throw new Exception($"first process: {first}");
            if (second.Misses != 0 || second.Hits < first.Misses || second.Failures != 0) throw new Exception($"second process: {second}, first: {first}");
            if (second.Results != first.Results || !first.Results.EndsWith(",500500")) throw new Exception($"results: {first.Results} and {second.Results}");
        }
        finally { if (Directory.Exists(folder)) Directory.Delete(folder, recursive: true); }
    }

    [TestMethod]
    public async Task OpenCLKernelStore_DamagedOrRefusedFile_IsBuiltAgainAndReplaced()
    {
        const string name = nameof(StructKernel);
        await WithStoreAsync(async () =>
        {
            float[] want;
            string source;
            string path;
            using (var start = new Start())
            {
                want = await start.RunAsync(name);
                source = start.Source(name);
                await OpenCLKernelStore.FlushAsync();
                // the options are CLKernel's own: the file of this source is found by its content
                path = Files().Single(f => OptionsOf(start, source, f) is not null);
            }
            var good = File.ReadAllBytes(path);
            string options;
            using (var start = new Start()) options = OptionsOf(start, source, path)!;
            byte[] Flipped(int at) { var copy = (byte[])good.Clone(); copy[at] ^= 0x20; return copy; }
            var bad = new (string What, byte[] Content, int Failures)[]
            {
                ("empty", [], 0),
                ("cut short", good[..(good.Length / 2)], 0),
                ("another layout", Flipped(3), 0),
                ("one bit changed", Flipped(good.Length - 20), 0),
                ("another source", OpenCLKernelStore.Write(source + " ", options, OpenCLKernelStore.Read(source, options, good)!), 0),
                ("a binary the driver refuses", OpenCLKernelStore.Write(source, options, "this is no program"u8.ToArray()), 1),
            };
            foreach (var (what, content, failures) in bad)
            {
                File.WriteAllBytes(path, content);
                OpenCLKernelStore.ResetCounters();
                using (var start = new Start()) CheckSame(want, await start.RunAsync(name), what);
                await OpenCLKernelStore.FlushAsync();
                Check(OpenCLKernelStore.Saved == 1 && OpenCLKernelStore.Misses == 1 && OpenCLKernelStore.Failures == failures, what);
                Check(OpenCLKernelStore.Read(source, options, File.ReadAllBytes(path)) is not null, $"{what}: the file was not replaced");
            }
            OpenCLKernelStore.ResetCounters();
            using (var start = new Start()) CheckSame(want, await start.RunAsync(name), "the replaced file");
            Check(OpenCLKernelStore.Misses == 0 && OpenCLKernelStore.Failures == 0, "the replaced file is not used");
        });
    }

    /// <summary>The build options with which this source has this file, or null.</summary>
    static string? OptionsOf(Start start, string source, string file)
    {
        var version = "-cl-std=" + start.Accelerator.Backend.CLStdVersion;
        foreach (var options in new[] { version, version + " -cl-fp32-correctly-rounded-divide-sqrt" })
            if (string.Equals(OpenCLKernelStore.FileOf(start.Accelerator.Device, source, options), file, StringComparison.OrdinalIgnoreCase)) return options;
        return null;
    }

    [TestMethod]
    public async Task OpenCLKernelStore_OffByDefault_SizeLimit_Clear()
    {
        Check(!OpenCLKernelStore.Enabled, "the store is on without being asked for");
        await WithStoreAsync(async () =>
        {
            OpenCLKernelStore.Enabled = false;
            using (var start = new Start()) await start.RunAsync(nameof(ScaleKernel));
            await OpenCLKernelStore.FlushAsync();
            Check(Files().Length == 0, "written while off");

            OpenCLKernelStore.Enabled = true;
            using (var start = new Start())
            {
                await start.RunAsync(nameof(ScaleKernel));
                await OpenCLKernelStore.FlushAsync();
                var oldest = Files();
                Check(oldest.Length > 0, "nothing was written");
                foreach (var file in oldest) File.SetLastWriteTimeUtc(file, DateTime.UtcNow.AddDays(-3));
                OpenCLKernelStore.MaxBytes = 1;
                await start.RunAsync(nameof(MathKernel));
                await OpenCLKernelStore.FlushAsync();
                Check(!oldest.Any(File.Exists), "the longest unused kernels are still there past the size limit");
            }
            OpenCLKernelStore.MaxBytes = long.MaxValue;
            using (var start = new Start()) foreach (var name in Kernels) await start.RunAsync(name);
            await OpenCLKernelStore.FlushAsync();
            Check(Files().Length >= Kernels.Length, "after storing all");
            await OpenCLKernelStore.ClearAsync();
            Check(Files().Length == 0 && OpenCLKernelStore.Failures == 0, "after ClearAsync");
        });
    }
}
