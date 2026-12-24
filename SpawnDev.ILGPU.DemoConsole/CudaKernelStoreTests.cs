using System.Diagnostics;
using System.Reflection;
using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Backends.EntryPoints;
using ILGPU.Backends.PTX;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;

/// <summary>
/// <see cref="CudaKernelStore"/>: a kernel compiled in one start is loaded in the next one without the compiler, and only while
/// everything its PTX depends on is unchanged. A "start" is a new context and accelerator here; the file is all they share.
/// Every test uses a folder of its own and leaves the store off, as it was.
/// </summary>
public class CudaKernelStoreTests
{
    const int GroupSize = 64, Groups = 5, N = GroupSize * Groups;

    static readonly int[] Table = [3, 1, 4, 1, 5, 9, 2, 6];
    static int s_mutable = 7;

    static void ScaleKernel(Index1D i, ArrayView<float> data, ArrayView<float> output, float scale) =>
        output[i] = data[i] * scale + 0.25f;

    static void MathKernel(Index1D i, ArrayView<float> data, ArrayView<float> output, float scale) =>
        output[i] = XMath.Sin(data[i]) * scale + XMath.Exp(-data[i] * data[i]);

    static void TableKernel(Index1D i, ArrayView<float> data, ArrayView<float> output, float scale) =>
        output[i] = data[i] + Table[i & 7] * scale;

    static void MutableStaticKernel(Index1D i, ArrayView<float> data, ArrayView<float> output, float scale) =>
        output[i] = data[i] * scale + s_mutable;

    static void SpecializedKernel(Index1D i, ArrayView<float> data, ArrayView<float> output, SpecializedValue<int> factor) =>
        output[i] = data[i] * factor;

    // static AND dynamic shared memory: the launcher takes both sizes from the entry point, which a stored kernel rebuilds
    static void SharedKernel(ArrayView<float> data, ArrayView<float> output, float scale)
    {
        var fixedPart = SharedMemory.Allocate<float>(GroupSize);
        var dynamicPart = SharedMemory.GetDynamic<float>();
        int t = Group.IdxX, g = Grid.GlobalIndex.X;
        fixedPart[t] = data[g] * scale;
        dynamicPart[t] = data[g] + 1f;
        Group.Barrier();
        output[g] = fixedPart[(t + 1) % GroupSize] + dynamicPart[(t + 7) % GroupSize];
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    static float InAFunction(float value, int turns)
    {
        for (int k = 0; k < turns; k++) value = value * 0.5f + k;
        return value;
    }

    // a function of its own, with parameters, a result and labels: names that are numbered
    static void FunctionKernel(Index1D i, ArrayView<float> data, ArrayView<float> output, float scale) =>
        output[i] = InAFunction(data[i], i % 5) + InAFunction(scale, 3);

    static MethodInfo Kernel(string name) => typeof(CudaKernelStoreTests).GetMethod(name, BindingFlags.NonPublic | BindingFlags.Static)!;

    static EntryPointDescription Entry(string name) => name == nameof(SharedKernel)
        ? EntryPointDescription.FromExplicitlyGroupedKernel(Kernel(name))
        : EntryPointDescription.FromImplicitlyGroupedKernel(Kernel(name));

    // InlineMutableStaticArrays: TableKernel reads a static array, which the default mode refuses
    static void Default(Context.Builder b) => b.Cuda().LibDevice("", "").EnableAlgorithms().Arrays(ArrayMode.InlineMutableStaticArrays);

    /// <summary>One start of a program: its context and accelerator, and how many kernels it compiled.</summary>
    sealed class Start : IDisposable
    {
        public readonly Context Context;
        public readonly CudaAccelerator Accelerator;
        readonly long _before;

        public Start(Action<Context.Builder>? configure = null)
        {
            Context = Context.Create(configure ?? Default);
            if (Context.GetCudaDevices().Count == 0) { Context.Dispose(); throw new UnsupportedTestException("No CUDA devices found"); }
            Accelerator = Context.CreateCudaAccelerator(0);
            _before = Accelerator.Backend.CompiledKernelCount;
        }

        public long Compiled => Accelerator.Backend.CompiledKernelCount - _before;

        public string Ptx(string name) => ((PTXCompiledKernel)Accelerator.CompileKernel(Entry(name))).PTXAssembly;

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
                    Accelerator.LoadStreamKernel<ArrayView<float>, ArrayView<float>, float>(SharedKernel)(
                        new KernelConfig(Groups, GroupSize, SharedMemoryConfig.RequestDynamic<float>(GroupSize)), input.View, output.View, scale);
                    break;
                case nameof(SpecializedKernel):
                    Accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, SpecializedValue<int>>(SpecializedKernel)(
                        N, input.View, output.View, SpecializedValue.New(3));
                    break;
                default:
                    Accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, float>(
                        Kernel(name).CreateDelegate<Action<Index1D, ArrayView<float>, ArrayView<float>, float>>())(
                        N, input.View, output.View, scale);
                    break;
            }
            await Accelerator.SynchronizeAsync();
            return await output.CopyToHostAsync<float>();
        }

        public void Dispose() { Accelerator.Dispose(); Context.Dispose(); }
    }

    static async Task WithStoreAsync(Func<Task> test)
    {
        var folder = Path.Combine(Path.GetTempPath(), "SpawnDev.ILGPU.CudaKernelStoreTests", Guid.NewGuid().ToString("N"));
        var (oldFolder, oldMax) = (CudaKernelStore.Directory, CudaKernelStore.MaxBytes);
        try
        {
            CudaKernelStore.Directory = folder;
            CudaKernelStore.ResetCounters();
            CudaKernelStore.Enabled = true;
            await test();
        }
        finally
        {
            CudaKernelStore.Enabled = false;
            await CudaKernelStore.ClearAsync();
            (CudaKernelStore.Directory, CudaKernelStore.MaxBytes) = (oldFolder, oldMax);
            if (Directory.Exists(folder)) Directory.Delete(folder, recursive: true);
        }
    }

    static string[] Files() => Directory.Exists(CudaKernelStore.BuildDirectory) ? Directory.GetFiles(CudaKernelStore.BuildDirectory) : [];

    static void Check(bool ok, string what)
    {
        if (!ok) throw new Exception($"{what} [hits {CudaKernelStore.Hits}, misses {CudaKernelStore.Misses}, saved {CudaKernelStore.Saved}, " +
            $"failures {CudaKernelStore.Failures}, files {Files().Length}, last: {CudaKernelStore.LastFailure ?? "-"}]");
    }

    static void CheckSameText(string want, string got, string what)
    {
        if (want == got) return;
        var (a, b) = (want.Split('\n'), got.Split('\n'));
        var different = Enumerable.Range(0, Math.Min(a.Length, b.Length)).Where(i => a[i] != b[i]).ToArray();
        throw new Exception($"{what}: {a.Length} and {b.Length} lines, {different.Length} differ: " +
            string.Join(" || ", different.Take(6).Select(i => $"{i}: {a[i].Trim()} <> {b[i].Trim()}")));
    }

    static void CheckSame(float[] want, float[] got, string what)
    {
        for (int i = 0; i < want.Length; i++)
            if (BitConverter.SingleToInt32Bits(want[i]) != BitConverter.SingleToInt32Bits(got[i]))
                throw new Exception($"{what}: output[{i}] = {got[i]}, expected {want[i]}");
    }

    static readonly string[] Storable = [nameof(ScaleKernel), nameof(MathKernel), nameof(TableKernel), nameof(SharedKernel)];

    // The driver keeps what it has compiled by the text: a kernel has to have the same one in every run, whatever was compiled before it.
    [TestMethod]
    public void Cuda_Ptx_DoesNotDependOnWhatWasCompiledBefore()
    {
        string[] kernels = [.. Storable, nameof(FunctionKernel)];
        var texts = new Dictionary<string, string>();
        using (var start = new Start()) foreach (var name in kernels) texts[name] = start.Ptx(name);
        using (var start = new Start())
            foreach (var name in kernels.Reverse())
            {
                var again = start.Ptx(name);
                if (again.Contains('\u0001')) throw new Exception($"{name}: a name was not numbered");
                CheckSameText(texts[name], again, $"{name} in another order");
            }
        if (!texts[nameof(FunctionKernel)].Contains(nameof(InAFunction))) throw new Exception("the test kernel has no function of its own any more");
    }

    [TestMethod]
    public async Task CudaKernelStore_SecondStart_LoadsEveryKernelWithoutCompiling()
    {
        // what the kernels compute without any store
        var want = new Dictionary<string, float[]>();
        using (var plain = new Start())
            foreach (var name in Storable) want[name] = await plain.RunAsync(name);

        await WithStoreAsync(async () =>
        {
            var ptx = new Dictionary<string, string>();
            var watch = Stopwatch.StartNew();
            double first, second;
            using (var start = new Start())
            {
                watch.Restart();
                foreach (var name in Storable) ptx[name] = start.Ptx(name);
                first = watch.Elapsed.TotalMilliseconds;
                foreach (var name in Storable) CheckSame(want[name], await start.RunAsync(name), $"first start, {name}");
                Check(start.Compiled == Storable.Length, $"the first start compiled {start.Compiled} kernels, expected {Storable.Length}");
            }
            await CudaKernelStore.FlushAsync();
            // (hits are possible here already: ILGPU holds compiled kernels weakly, and one it let go is asked for again)
            Check(CudaKernelStore.Saved == Storable.Length && Files().Length == Storable.Length, "after the first start");
            int hits = CudaKernelStore.Hits;

            using (var start = new Start())
            {
                watch.Restart();
                foreach (var name in Storable)
                    Check(start.Ptx(name) == ptx[name], $"{name}: the stored PTX is not the compiled one");
                second = watch.Elapsed.TotalMilliseconds;
                foreach (var name in Storable) CheckSame(want[name], await start.RunAsync(name), $"second start, {name}");
                Check(start.Compiled == 0, $"the second start compiled {start.Compiled} kernels");
            }
            Check(CudaKernelStore.Hits - hits >= Storable.Length && CudaKernelStore.Failures == 0, "after the second start");
            Console.WriteLine($"[report] {Storable.Length} kernels to PTX: {first:F1} ms compiled, {second:F1} ms from the store");
        });
    }

    [TestMethod]
    public async Task CudaKernelStore_OtherSettings_NeverShareAKernel()
    {
        var settings = new (string Name, Action<Context.Builder> Configure)[]
        {
            ("default", Default),
            ("no algorithms", b => b.Cuda().LibDevice("", "")),
            ("O1", b => { Default(b); b.Optimize(OptimizationLevel.O1); }),
            ("contraction", b => { Default(b); b.EnableFloatingPointContraction(); }),
            ("fast math", b => { Default(b); b.Math(MathMode.Fast); }),
            ("default PTX mode", b => { Default(b); b.PTXBackend(PTXBackendMode.Default); }),
        };
        await WithStoreAsync(async () =>
        {
            for (int i = 0; i < settings.Length; i++)
            {
                using var start = new Start(settings[i].Configure);
                start.Ptx(nameof(ScaleKernel));
                Check(start.Compiled == 1 && CudaKernelStore.Hits == 0, $"\"{settings[i].Name}\" was given the kernel of another setting");
                await CudaKernelStore.FlushAsync();
                Check(Files().Length == i + 1, $"\"{settings[i].Name}\" has no file of its own");
            }
            // and each one finds its own again
            foreach (var (name, configure) in settings)
            {
                using var start = new Start(configure);
                start.Ptx(nameof(ScaleKernel));
                Check(start.Compiled == 0, $"\"{name}\" did not find its kernel");
            }
            // the specialization and the launch kind are part of the key too
            using var more = new Start();
            var backend = (PTXBackend)more.Accelerator.Backend;
            var plain = CudaKernelStore.KeyOf(backend, Entry(nameof(ScaleKernel)), KernelSpecialization.Empty);
            Check(plain != CudaKernelStore.KeyOf(backend, Entry(nameof(ScaleKernel)), new KernelSpecialization(128, null)), "same key for a specialization");
            Check(plain != CudaKernelStore.KeyOf(backend, EntryPointDescription.FromExplicitlyGroupedKernel(Kernel(nameof(ScaleKernel))),
                KernelSpecialization.Empty), "same key for an explicitly grouped load");
        });
    }

    /// <summary>
    /// One real start of a program with the store in <paramref name="folder"/>, for the test below. It ends right after its last
    /// kernel: the writes must still reach the disk.
    /// </summary>
    public static async Task<int> StartOnceAsync(string folder)
    {
        CudaKernelStore.Directory = folder;
        CudaKernelStore.BeforeWrite = static () => Thread.Sleep(100);   // so that writes are pending when the program ends
        CudaKernelStore.Enabled = true;
        using var start = new Start();
        using var results = System.Security.Cryptography.IncrementalHash.CreateHash(System.Security.Cryptography.HashAlgorithmName.SHA256);
        foreach (var name in Storable)
            results.AppendData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(await start.RunAsync(name)));
        // a library kernel: generic, with a struct body
        using var numbers = start.Accelerator.Allocate1D(Enumerable.Range(1, 1000).ToArray());
        int sum = start.Accelerator.Reduce<int, AddInt32>(start.Accelerator.DefaultStream, numbers.View);
        Console.WriteLine($"cuda-store compiled={start.Compiled} hits={CudaKernelStore.Hits} failures={CudaKernelStore.Failures} " +
            $"results={Convert.ToHexString(results.GetHashAndReset())},{sum} last={CudaKernelStore.LastFailure ?? "-"}");
        return 0;
    }

    static async Task<(int Compiled, int Hits, int Failures, string Results)> StartProcessAsync(string folder)
    {
        var program = Environment.ProcessPath!;
        var info = new ProcessStartInfo(program) { CreateNoWindow = true, UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true };
        if (Path.GetFileNameWithoutExtension(program).Equals("dotnet", StringComparison.OrdinalIgnoreCase))
            info.ArgumentList.Add(typeof(CudaKernelStoreTests).Assembly.Location);
        info.ArgumentList.Add("cuda-kernel-store-start");
        info.ArgumentList.Add(folder);
        using var process = Process.Start(info)!;
        var (output, errors) = (process.StandardOutput.ReadToEndAsync(), process.StandardError.ReadToEndAsync());
        using var limit = new CancellationTokenSource(TimeSpan.FromSeconds(20));
        try { await process.WaitForExitAsync(limit.Token); }
        catch (OperationCanceledException) { process.Kill(); throw new Exception($"the started program did not end: {await output} {await errors}"); }
        var text = await output;
        var m = System.Text.RegularExpressions.Regex.Match(text, @"cuda-store compiled=(\d+) hits=(\d+) failures=(\d+) results=(\S+)");
        if (!m.Success) throw new Exception($"the started program said: {text} {await errors}");
        return (int.Parse(m.Groups[1].Value), int.Parse(m.Groups[2].Value), int.Parse(m.Groups[3].Value), m.Groups[4].Value);
    }

    [TestMethod]
    public async Task CudaKernelStore_NextProcess_LoadsEveryKernelWithoutCompiling()
    {
        using (new Start()) { }   // skips without a CUDA device
        var folder = Path.Combine(Path.GetTempPath(), "SpawnDev.ILGPU.CudaKernelStoreTests", Guid.NewGuid().ToString("N"));
        try
        {
            var first = await StartProcessAsync(folder);
            var second = await StartProcessAsync(folder);
            Console.WriteLine($"[report] first process: {first.Compiled} compiled, {first.Hits} loaded; second: {second.Compiled} compiled, {second.Hits} loaded");
            if (first.Compiled <= Storable.Length || first.Failures != 0) throw new Exception($"first process: {first}");
            if (second.Compiled != 0 || second.Hits < first.Compiled || second.Failures != 0) throw new Exception($"second process: {second}, first: {first}");
            if (second.Results != first.Results || !first.Results.EndsWith(",500500")) throw new Exception($"results: {first.Results} and {second.Results}");
        }
        finally { if (Directory.Exists(folder)) Directory.Delete(folder, recursive: true); }
    }

    [TestMethod]
    public async Task CudaKernelStore_DamagedOrOutdatedFile_IsCompiledAgainAndReplaced()
    {
        const string name = nameof(TableKernel);
        await WithStoreAsync(async () =>
        {
            string ptx;
            using (var start = new Start()) ptx = start.Ptx(name);
            await CudaKernelStore.FlushAsync();
            var path = Files().Single();
            var good = File.ReadAllBytes(path);
            var entry = CudaKernelStore.Read(good)!;
            Check(entry.StaticValues is not null, "the kernel reads a static table, but no value was recorded");
            Check(entry.Sources.Any(s => s.Name == typeof(CudaKernelStoreTests).Assembly.GetName().Name), "the kernel's own assembly is not recorded");

            byte[] Flipped(int at) { var copy = (byte[])good.Clone(); copy[at] ^= 0x20; return copy; }
            var stale = entry.Sources.Select(s => s with { }).ToArray();
            stale[^1] = stale[^1] with { Mvid = Guid.NewGuid() };
            var bad = new (string What, byte[] Content)[]
            {
                ("empty", []),
                ("cut short", good[..(good.Length / 2)]),
                ("another layout", Flipped(3)),
                ("one bit changed in the PTX", Flipped(good.Length - 20)),
                ("an assembly was rebuilt", CudaKernelStore.Write(entry with { Sources = stale })),
                ("a static value changed", CudaKernelStore.Write(entry with { StaticValues = new string('0', 64) })),
                ("another kernel's key", CudaKernelStore.Write(entry with { Key = entry.Key + "x" })),
            };
            foreach (var (what, content) in bad)
            {
                File.WriteAllBytes(path, content);
                using (var start = new Start())
                {
                    CheckSameText(ptx, start.Ptx(name), $"{what}: wrong PTX");
                    Check(start.Compiled == 1, $"{what}: the file was used");
                }
                await CudaKernelStore.FlushAsync();
                var replaced = CudaKernelStore.Read(File.ReadAllBytes(path));
                Check(replaced is not null && replaced.Key == entry.Key && replaced.StaticValues == entry.StaticValues
                    && replaced.Sources.SequenceEqual(entry.Sources) && replaced.Ptx == ptx, $"{what}: the file was not replaced");
            }
            Check(CudaKernelStore.Hits == 0 && CudaKernelStore.Failures == 0, "after the damaged files");
            using (var start = new Start()) { start.Ptx(name); Check(start.Compiled == 0, "the replaced file is not used"); }
        });
    }

    [TestMethod]
    public async Task CudaKernelStore_RunTimeValues_AreNotStored()
    {
        await WithStoreAsync(async () =>
        {
            using (var start = new Start()) await start.RunAsync(nameof(SpecializedKernel));
            await CudaKernelStore.FlushAsync();
            Check(Files().Length == 0 && CudaKernelStore.Hits + CudaKernelStore.Misses + CudaKernelStore.Saved == 0, "a specialized kernel reached the store");

            // the value of a mutable static is compiled in: 7 must not come back after it became 8
            Action<Context.Builder> mutable = b => { Default(b); b.StaticFields(StaticFieldMode.MutableStaticFields); };
            float[] before, after;
            try
            {
                using (var start = new Start(mutable)) before = await start.RunAsync(nameof(MutableStaticKernel));
                s_mutable = 8;
                using (var start = new Start(mutable)) after = await start.RunAsync(nameof(MutableStaticKernel));
            }
            finally { s_mutable = 7; }
            await CudaKernelStore.FlushAsync();
            Check(after[200] - before[200] == 1f, $"mutable static: {before[200]} then {after[200]}");
            Check(Files().Length == 0, "a kernel with a mutable static was stored");
        });
    }

    [TestMethod]
    public async Task CudaKernelStore_OffByDefault_SizeLimit_Clear()
    {
        Check(!CudaKernelStore.Enabled, "the store is on without being asked for");
        await WithStoreAsync(async () =>
        {
            CudaKernelStore.Enabled = false;
            using (var start = new Start()) start.Ptx(nameof(ScaleKernel));
            await CudaKernelStore.FlushAsync();
            Check(Files().Length == 0, "written while off");

            CudaKernelStore.Enabled = true;
            using (var start = new Start())
            {
                start.Ptx(nameof(ScaleKernel));
                await CudaKernelStore.FlushAsync();
                var oldest = Files().Single();
                File.SetLastWriteTimeUtc(oldest, DateTime.UtcNow.AddDays(-3));
                CudaKernelStore.MaxBytes = new FileInfo(oldest).Length + 1;
                start.Ptx(nameof(TableKernel));
                await CudaKernelStore.FlushAsync();
                Check(!File.Exists(oldest), "the longest unused kernel is still there past the size limit");
            }
            CudaKernelStore.MaxBytes = long.MaxValue;
            using (var start = new Start()) foreach (var name in Storable) start.Ptx(name);
            await CudaKernelStore.FlushAsync();
            Check(Files().Length == Storable.Length, "after storing all");
            await CudaKernelStore.ClearAsync();
            Check(!Directory.Exists(CudaKernelStore.BuildDirectory) && CudaKernelStore.Failures == 0, "after ClearAsync");
        });
    }

    [TestMethod]
    public async Task CudaKernelStore_ManyThreads_SameKernels()
    {
        await WithStoreAsync(async () =>
        {
            for (int round = 0; round < 2; round++)
            {
                var starts = Enumerable.Range(0, 3).Select(_ => new Start()).ToArray();
                try
                {
                    var texts = new string[starts.Length * Storable.Length * 2];
                    Parallel.For(0, texts.Length, i => texts[i] = starts[i % starts.Length].Ptx(Storable[i / starts.Length % Storable.Length]));
                    for (int i = 0; i < texts.Length; i++)
                    {
                        var (want, got) = (texts[i / starts.Length % Storable.Length * starts.Length], texts[i]);
                        CheckSameText(want, got, $"round {round}: text {i} differs");
                    }
                    if (round == 1) Check(starts.All(s => s.Compiled == 0), "the second round compiled");
                }
                finally { foreach (var start in starts) start.Dispose(); }
                await CudaKernelStore.FlushAsync();
                Check(Files().Length == Storable.Length && CudaKernelStore.Failures == 0, $"round {round}");
            }
        });
    }
}
