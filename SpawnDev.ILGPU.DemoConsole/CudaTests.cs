using ILGPU;
using ILGPU.Algorithms.PTX;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.SpawnJS.Cryptography;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using SpawnDev.ILGPU.Demo.Shared.UnitTests;

public partial class CudaTests : BackendTestBase
{
    public CudaTests(IPortableCrypto crypto, SpawnDev.WebTorrent.WebTorrentClient webTorrentClient) : base(crypto, webTorrentClient) { }
    protected override string BackendName => "CUDA";

    static void UniformsLoopCounterKernel(Index1D i, ArrayView<int> data, ArrayView<int> o)
    {
        int n = 0;
        while (n < data[i])
            n++;
        if (n > 3) o[i] = n * 7;
        else o[i] = -n;
    }

    static void UniformsAtomicSlotKernel(Index1D i, ArrayView<int> counter, ArrayView<int> o)
    {
        int slot = Atomic.Add(ref counter[0], 1);
        if (slot < 5) o[i] = 1;
        else o[i] = 2;
    }

    // The branch is on the thread index itself (not a value loaded through it): an implicitly grouped kernel's index
    // parameter started as uniform in the analysis (SpawnDev.Codecs VP9 plane pack, Geordi 2026-11-08).
    static void UniformsThreadIndexKernel(Index1D i, ArrayView<int> data, ArrayView<int> o)
    {
        if (i < data.IntLength / 2) o[i] = 1;
        else o[i] = 2;
    }

    static void UniformsSharedWordKernel(Index1D i, ArrayView<int> state, ArrayView<int> o)
    {
        int cur = state[0];
        if (cur > 3) o[i] = 1;
        else o[i] = 2;
    }

    // At O2 (the default since 5.4.9) the PTX backend marks a branch `bra.uni` when ILGPU's Uniforms analysis calls its
    // condition uniform, and ptxas may then compute that condition once per warp. The analysis followed data only, so a
    // loop counter threads leave at different iterations (a phi of uniform values), an atomic's result and a load from
    // one address all counted as uniform; SpawnDev.Codecs' CUDA JPEG Huffman kernels came out wrong (2026-10-28). Every
    // branch in these kernels depends on the thread, so none may be `bra.uni`. Checks the PTX: a wrong `.uni` does not
    // fail reliably at run time in a small kernel.
    [TestMethod]
    public async Task O2_PtxBranchesOnThreadDependentValues_AreNotUniform()
    {
        using var context = Context.Create(builder => builder.Cuda().Optimize(OptimizationLevel.O2));
        if (context.GetCudaDevices().Count == 0)
            throw new UnsupportedTestException("No CUDA devices found");
        using var accelerator = context.CreateCudaAccelerator(0);
        var bad = new List<string>();
        foreach (var (name, method) in new (string, System.Reflection.MethodInfo)[]
        {
            ("loop counter", ((Action<Index1D, ArrayView<int>, ArrayView<int>>)UniformsLoopCounterKernel).Method),
            ("atomic slot", ((Action<Index1D, ArrayView<int>, ArrayView<int>>)UniformsAtomicSlotKernel).Method),
            ("load of one word", ((Action<Index1D, ArrayView<int>, ArrayView<int>>)UniformsSharedWordKernel).Method),
            ("thread index", ((Action<Index1D, ArrayView<int>, ArrayView<int>>)UniformsThreadIndexKernel).Method),
        })
        {
            var ptx = ((ILGPU.Backends.PTX.PTXCompiledKernel)accelerator.CompileKernel(
                ILGPU.Backends.EntryPoints.EntryPointDescription.FromImplicitlyGroupedKernel(method))).PTXAssembly;
            // Conditional branches only: an unconditional `bra.uni` is uniform by definition.
            int uni = System.Text.RegularExpressions.Regex.Matches(ptx, @"@!?%p\d+\s+bra\.uni\b").Count;
            if (uni != 0) bad.Add($"{name}: {uni} conditional bra.uni");
        }
        await Task.CompletedTask;
        if (bad.Count > 0) throw new Exception("thread-dependent branches emitted as uniform: " + string.Join("; ", bad));
    }

    static void ExpF32Kernel(Index1D i, ArrayView<float> x, ArrayView<float> y) => y[i] = MathF.Exp(x[i]);

    static void InlineMathKernel(Index1D i, ArrayView<float> x, ArrayView<double> d, ArrayView<float> y, ArrayView<double> yd)
    {
        y[i] = MathF.Floor(x[i]) + MathF.Ceiling(x[i]) + MathF.Sqrt(x[i]) + IntrinsicMath.CPUOnly.Exp2(x[i])
            + IntrinsicMath.CPUOnly.Rsqrt(x[i]);
        yd[i] = Math.Floor(d[i]) + Math.Ceiling(d[i]) + Math.Sqrt(d[i]) + IntrinsicMath.CPUOnly.Rsqrt(d[i]);
    }

    // The inputs of the exp tests: every 61st float bit pattern in [-104, 89] (both signs), the overflow / underflow
    // edges, the subnormal-result range and the specials.
    static float[] ExpTestInputs()
    {
        var list = new List<float>();
        for (uint bits = 0; bits < 0x42B20000u; bits += 61) list.Add(BitConverter.UInt32BitsToSingle(bits));
        for (uint bits = 0x80000000u; bits < 0xC2D00000u; bits += 61) list.Add(BitConverter.UInt32BitsToSingle(bits));
        list.AddRange(new[] { 88.72283f, 88.722839f, 88.72284f, 89f, 100f, -87.33654f, -87.4f, -100f, -103.97207f, -103.9721f,
            -104f, -150f, float.MaxValue, float.MinValue, float.Epsilon, -float.Epsilon, float.PositiveInfinity,
            float.NegativeInfinity, float.NaN, 0f, -0f, 1f, -1f });
        return list.ToArray();
    }

    // 5.4.21: MathF.Exp on CUDA is accurate in every configuration. Without the CUDA toolkit's LibDevice (most machines
    // have the driver only) ILGPU.Algorithms computed ex2.approx(x / ln 2): up to 63.8 ulp, and without Algorithms either
    // a float exp did not compile. Now: LibDevice's __nv_expf when it is loaded (1.93 ulp measured), else
    // PTXAccurateMath.Exp (2.07 ulp measured, exhaustively over every float on an RTX 4070). Asserts <= 2.1 ulp and exact
    // overflow / underflow / NaN / infinities in each configuration this machine can build.
    [TestMethod]
    public async Task MathFExp_AccurateWithOrWithoutLibDeviceOrAlgorithms()
    {
        var x = ExpTestInputs();
        var configs = new List<(string name, Action<Context.Builder> setup)>
        {
            ("no LibDevice, no Algorithms", b => b.Cuda().LibDevice("", "")),
            ("no LibDevice, Algorithms", b => b.Cuda().LibDevice("", "").EnableAlgorithms()),
        };
        var cudaPath = Environment.GetEnvironmentVariable("CUDA_PATH");
        if (!string.IsNullOrEmpty(cudaPath) && Directory.Exists(Path.Combine(cudaPath, "nvvm", "libdevice")))
        {
            configs.Add(("LibDevice", b => b.Cuda()));
            configs.Add(("LibDevice, Algorithms", b => b.Cuda().EnableAlgorithms()));
        }
        var report = new List<string>();
        foreach (var (name, setup) in configs)
        {
            using var context = Context.Create(setup);
            if (context.GetCudaDevices().Count == 0)
                throw new UnsupportedTestException("No CUDA devices found");
            using var accelerator = context.CreateCudaAccelerator(0);
            using var xb = accelerator.Allocate1D(x);
            using var yb = accelerator.Allocate1D<float>(x.Length);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(ExpF32Kernel);
            kernel(x.Length, xb.View, yb.View);
            await accelerator.SynchronizeAsync();
            var y = await yb.CopyToHostAsync<float>();
            double maxUlp = 0; float worst = 0;
            for (int i = 0; i < x.Length; i++)
            {
                if (float.IsNaN(x[i]))
                {
                    if (!float.IsNaN(y[i])) throw new Exception($"{name}: exp(NaN) = {y[i]:R}");
                    continue;
                }
                double exact = Math.Exp(x[i]);
                float rounded = (float)exact;
                if (float.IsInfinity(rounded) || rounded == 0f || float.IsInfinity(y[i]) || y[i] == 0f)
                {
                    if (y[i] != rounded) throw new Exception($"{name}: exp({x[i]:R}) = {y[i]:R}, correctly rounded {rounded:R}");
                    continue;
                }
                double ulp = Math.Abs(y[i] - exact) / Math.ScaleB(1.0, Math.Max(Math.ILogB(Math.Abs((double)rounded)), -126) - 23);
                if (ulp > maxUlp) { maxUlp = ulp; worst = x[i]; }
            }
            report.Add($"{name}: {maxUlp:F3} ulp at {worst:R}");
            if (maxUlp > 2.1)
                throw new Exception($"{name}: exp off by {maxUlp:F3} ulp at x = {worst:R} (limit 2.1). " + string.Join("; ", report));
        }
        Console.WriteLine("[MathFExp] " + string.Join("; ", report));
    }

    // 5.4.21: with LibDevice loaded, f32/f64 floor, ceiling, sqrt and rsqrt and f32 exp2 compile to their one PTX instruction
    // each (cvt.rmi / cvt.rpi / sqrt.rn exact; LibDevice's exp2f / rsqrtf / rsqrt are themselves ex2.approx / rsqrt.approx),
    // not to a call to a separate __nv_* function, which ptxas does not inline (222 of SpawnDev.ILGPU.ML's 895 kernels had
    // such calls). Offline PTX, no CUDA device needed; skips without the toolkit.
    [TestMethod]
    public Task LibDevice_SingleInstructionMath_CompilesWithoutCalls()
    {
        using var context = Context.Create(b => b.Cuda().EnableAlgorithms());
        if (string.IsNullOrEmpty(context.Properties.LibNvvmPath) || string.IsNullOrEmpty(context.Properties.LibDevicePath))
            throw new UnsupportedTestException("No CUDA toolkit LibDevice on this machine");
        using var nvvm = ILGPU.Runtime.Cuda.NvvmAPI.Create(context.Properties.LibNvvmPath, context.Properties.LibDevicePath);
        using var backend = new ILGPU.Backends.PTX.PTXBackend(context, new CudaCapabilityContext(CudaArchitecture.SM_89),
            CudaArchitecture.SM_89, CudaInstructionSet.ISA_85, nvvm);
        var entry = ILGPU.Backends.EntryPoints.EntryPointDescription.FromImplicitlyGroupedKernel(
            ((Action<Index1D, ArrayView<float>, ArrayView<double>, ArrayView<float>, ArrayView<double>>)InlineMathKernel).Method);
        var ptx = ((ILGPU.Backends.PTX.PTXCompiledKernel)backend.Compile(entry, default(KernelSpecialization))).PTXAssembly;
        var calls = ptx.Split('\n').Where(l => l.TrimStart().StartsWith("call")).Select(l => l.Trim()).ToList();
        if (calls.Count > 0)
            throw new Exception($"{calls.Count} call(s) in the PTX, first: {calls[0]}");
        foreach (var instr in new[] { "cvt.rmi.f32.f32", "cvt.rpi.f32.f32", "sqrt.rn.f32", "cvt.rmi.f64.f64", "cvt.rpi.f64.f64", "sqrt.rn.f64",
            "ex2.approx.f32", "rsqrt.approx.f32", "rsqrt.approx.f64" })
            if (!ptx.Contains(instr)) throw new Exception($"'{instr}' not in the PTX");
        return Task.CompletedTask;
    }

    static void LibDeviceCosF64Kernel(Index1D i, ArrayView<double> x, ArrayView<double> y) => y[i] = Math.Cos(x[i]);

    // Double Math.Cos on PTX comes from LibDevice (CUDA toolkit) or from Algorithms' software math. CUDA 13 on Windows
    // moved nvvm64_*.dll into nvvm\bin\x64 and the auto-detection searched nvvm\bin only, so a plain Cuda() context
    // silently had no LibDevice and this kernel failed to compile (Geordi, SpawnDev.Codecs, 2026-11-08). No Algorithms here
    // on purpose: the toolkit is what must be found. Skips only on a machine without the toolkit (CUDA_PATH unset).
    [TestMethod]
    public async Task LibDevice_AutoDetected_DoubleCosCompilesWithoutAlgorithms()
    {
        var cudaPath = Environment.GetEnvironmentVariable("CUDA_PATH");
        if (string.IsNullOrEmpty(cudaPath) || !Directory.Exists(Path.Combine(cudaPath, "nvvm", "libdevice")))
            throw new UnsupportedTestException("No CUDA toolkit (CUDA_PATH with nvvm\\libdevice) on this machine");
        using var context = Context.Create(builder => builder.Cuda());
        if (context.GetCudaDevices().Count == 0)
            throw new UnsupportedTestException("No CUDA devices found");
        if (string.IsNullOrEmpty(context.Properties.LibNvvmPath) || string.IsNullOrEmpty(context.Properties.LibDevicePath))
            throw new Exception($"LibDevice not auto-detected under {cudaPath} (LibNvvmPath='{context.Properties.LibNvvmPath}', " +
                $"LibDevicePath='{context.Properties.LibDevicePath}')");
        using var accelerator = context.CreateCudaAccelerator(0);
        const int n = 4096;
        var x = new double[n];
        for (int i = 0; i < n; i++) x[i] = (i - n / 2) * 0.01234567890123;
        using var xb = accelerator.Allocate1D(x);
        using var yb = accelerator.Allocate1D<double>(n);
        var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<double>, ArrayView<double>>(LibDeviceCosF64Kernel);
        kernel(n, xb.View, yb.View);
        await accelerator.SynchronizeAsync();
        var y = await yb.CopyToHostAsync<double>();
        for (int i = 0; i < n; i++)
        {
            double want = Math.Cos(x[i]);
            if (Math.Abs(y[i] - want) > 1e-15)
                throw new Exception($"[{i}] cos({x[i]:R}) = {y[i]:R}, host {want:R}");
        }
    }

    // Dynamic shared memory above 48 KB a block (Tuvok, int8 / f16 tensor-core GEMM staging): CUDA launches it only after
    // cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES); ILGPU opts the kernel in on its first launch that needs it.
    // Every thread fills its stride of the whole buffer, then sums the mirrored entries, so each thread reads values other
    // threads wrote across the full size (a wrong size or a launch without the opt-in fails or reads garbage).
    static void BigDynamicSharedKernel(Index1D i, ArrayView<int> o, int n)
    {
        var shared = SharedMemory.GetDynamic<int>();
        int tid = Group.IdxX;
        for (int k = tid; k < n; k += Group.DimX)
            shared[k] = k * 7 + 3;
        Group.Barrier();
        int sum = 0;
        for (int k = tid; k < n; k += Group.DimX)
            sum += shared[n - 1 - k];
        o[Grid.GlobalIndex.X] = sum ^ Grid.IdxX;
    }

    static void StaticPlusDynamicSharedKernel(Index1D i, ArrayView<int> o, int n)
    {
        var tiles = SharedMemory.Allocate<int>(4096);   // 16 KB static
        var shared = SharedMemory.GetDynamic<int>();
        int tid = Group.IdxX;
        for (int k = tid; k < n; k += Group.DimX)
            shared[k] = k * 7 + 3;
        for (int k = tid; k < 4096; k += Group.DimX)
            tiles[k] = k * 5 + Grid.IdxX;
        Group.Barrier();
        int sum = 0;
        for (int k = tid; k < n; k += Group.DimX)
            sum += shared[n - 1 - k];
        for (int k = tid; k < 4096; k += Group.DimX)
            sum += tiles[4095 - k];
        o[Grid.GlobalIndex.X] = sum;
    }

    [TestMethod]
    public async Task DynamicSharedMemory_Above48KB_OptInAndLimit() => await RunTest(async accelerator =>
    {
        var cuda = (CudaAccelerator)accelerator;
        int optIn = cuda.MaxSharedMemoryPerGroupOptIn;
        if (optIn <= cuda.MaxSharedMemoryPerGroup)
            throw new UnsupportedTestException($"This GPU allows no shared memory above {cuda.MaxSharedMemoryPerGroup} bytes a block");
        const int groupSize = 256, groups = 3;
        var kernel = accelerator.LoadStreamKernel<Index1D, ArrayView<int>, int>(BigDynamicSharedKernel);
        using var output = accelerator.Allocate1D<int>(groups * groupSize);
        // sizes: below the default, above it (first opt-in), larger again (second opt-in), smaller (no new opt-in), the max
        foreach (int bytes in new[] { 32 * 1024, 64 * 1024, Math.Min(optIn, 96 * 1024), 56 * 1024, optIn })
        {
            int n = bytes / sizeof(int);
            output.MemSetToZero();
            kernel(new KernelConfig(groups, groupSize, SharedMemoryConfig.RequestDynamic<int>(n)), (Index1D)(groups * groupSize), output.View, n);
            await accelerator.SynchronizeAsync();
            var got = await output.CopyToHostAsync<int>();
            for (int g = 0; g < groups; g++)
                for (int t = 0; t < groupSize; t++)
                {
                    int want = 0;
                    for (int k = t; k < n; k += groupSize) want += (n - 1 - k) * 7 + 3;
                    want ^= g;
                    if (got[g * groupSize + t] != want)
                        throw new Exception($"{bytes} bytes of dynamic shared memory: group {g} thread {t} got {got[g * groupSize + t]}, expected {want}");
                }
        }
        // static AND dynamic over 48 KB (Tuvok's GEMM shape: 16 KB static scale tiles + 64 KB dynamic stage buffers)
        if (optIn >= 16 * 1024 + 64 * 1024)
        {
            var mixed = accelerator.LoadStreamKernel<Index1D, ArrayView<int>, int>(StaticPlusDynamicSharedKernel);
            int n = 64 * 1024 / sizeof(int);
            output.MemSetToZero();
            mixed(new KernelConfig(groups, groupSize, SharedMemoryConfig.RequestDynamic<int>(n)), (Index1D)(groups * groupSize), output.View, n);
            await accelerator.SynchronizeAsync();
            var got = await output.CopyToHostAsync<int>();
            for (int g = 0; g < groups; g++)
                for (int t = 0; t < groupSize; t++)
                {
                    int want = 0;
                    for (int k = t; k < n; k += groupSize) want += (n - 1 - k) * 7 + 3;
                    for (int k = t; k < 4096; k += groupSize) want += (4095 - k) * 5 + g;
                    if (got[g * groupSize + t] != want)
                        throw new Exception($"16 KB static + 64 KB dynamic: group {g} thread {t} got {got[g * groupSize + t]}, expected {want}");
                }
        }
        // more than the device allows: a clear NotSupportedException naming the limit, not a driver error at launch
        try
        {
            int n = (optIn + 4096) / sizeof(int);
            kernel(new KernelConfig(groups, groupSize, SharedMemoryConfig.RequestDynamic<int>(n)), (Index1D)(groups * groupSize), output.View, n);
            await accelerator.SynchronizeAsync();
            throw new Exception($"{optIn + 4096} bytes of dynamic shared memory launched on a device that allows {optIn}");
        }
        catch (NotSupportedException e) when (e.Message.Contains(optIn.ToString())) { }
    });

    static void ForkAddKernel(Index1D i, ArrayView<int> data, int amount) => data[i] += amount;

    static void ForkJoinSumKernel(Index1D i, ArrayView<int> a, ArrayView<int> b, ArrayView<int> sum) => sum[i] = a[i] + b[i];

    // A copy between overlapping ranges of one buffer is several copies on the stream (one Cuda copy is undefined for them: 2 MB came
    // out wrong). A capture must record all of them: first without the stream's scratch buffer (it cannot be allocated mid-capture),
    // then with it (a copy before the capture allocated it).
    [TestMethod]
    public async Task Cuda_Flush_StartsTheWork() => await RunTest(async accelerator =>
        Console.WriteLine($"[report] CUDA {accelerator.Name}: {await FlushCheck.Run(accelerator)}"));

    static void FlushAddKernel(Index1D i, ArrayView<int> data) => data[i] += i + 1;

    // CUDA: a query of a stream that is captured, or of the default stream meanwhile, makes the captured graph invalid.
    // Flush has to leave both alone then, and has to work again afterwards.
    [TestMethod]
    public async Task CudaGraph_FlushDuringACapture_LeavesTheGraphValid() => await RunTest(async accelerator =>
    {
        if (!CudaStream.SupportsGraphCapture)
            throw new UnsupportedTestException("The CUDA driver has no graph API");
        const int length = 1000, replays = 3;
        using var data = accelerator.Allocate1D<int>(length);
        using var stream = (CudaStream)accelerator.CreateStream();
        data.MemSetToZero(stream);
        var kernel = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>>(FlushAddKernel);
        kernel(stream, (Index1D)length, data.View);   // compiled and run once before the capture
        stream.Synchronize();
        foreach (var mode in new[] { CudaStreamCaptureMode.ThreadLocal, CudaStreamCaptureMode.Global })
        {
            data.MemSetToZero(stream);
            stream.Flush();
            stream.Synchronize();
            stream.BeginCapture(mode);
            kernel(stream, (Index1D)length, data.View);
            stream.Flush();
            accelerator.DefaultStream.Flush();
            accelerator.Flush();
            kernel(stream, (Index1D)length, data.View);
            using var graph = stream.EndCapture();   // throws when the graph is invalid
            using var exec = graph.Instantiate();
            for (int r = 0; r < replays; r++) exec.Launch(stream);
            stream.Flush();
            stream.Synchronize();
            var got = data.GetAsArray1D();
            for (int i = 0; i < length; i++)
                if (got[i] != 2 * replays * (i + 1)) throw new Exception($"{mode}: element {i} = {got[i]}, expected {2 * replays * (i + 1)}");
        }
        await Task.CompletedTask;
    });

    // A chat records its step on a stream that stands in for the default one, while a voice on the same accelerator launches from another
    // thread: until 5.4.102 those launches went to the recording stream, too, and into the graph.
    [TestMethod]
    public async Task CudaGraph_LaunchesOfOtherThreads_StayOutOfTheRecording() => await RunTest(async accelerator =>
    {
        if (!CudaStream.SupportsGraphCapture || !CudaGraphExec.SupportsChanges)
            throw new UnsupportedTestException("The CUDA driver cannot tell the operations of a graph");
        const int length = 1000, inside = 40, rounds = 20;
        using var data = accelerator.Allocate1D(new int[length]);
        using var others = accelerator.Allocate1D(new int[length]);
        using var stream = (CudaStream)accelerator.CreateStream();
        var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(FlushAddKernel);
        kernel((Index1D)length, others.View);
        accelerator.Synchronize();
        int launched = 1, during = 0;
        bool recording = false, stop = false;
        Exception? failed = null;
        var beside = new Thread(() =>
        {
            try
            {
                while (!Volatile.Read(ref stop))
                {
                    bool now = Volatile.Read(ref recording);
                    kernel((Index1D)length, others.View);
                    launched++;
                    if (now) Interlocked.Increment(ref during);
                    if (launched % 100 == 0) Thread.Sleep(1);
                }
            }
            catch (Exception e) { failed = e; }
        });
        beside.Start();
        try
        {
            using (accelerator.WithDefaultStream(stream))
                for (int round = 0; round < rounds; round++)
                {
                    stream.BeginCapture(CudaStreamCaptureMode.ThreadLocal, true);
                    Volatile.Write(ref recording, true);
                    for (int i = 0; i < inside; i++) { kernel((Index1D)length, data.View); Thread.SpinWait(500); }
                    Volatile.Write(ref recording, false);
                    using var graph = stream.EndCapture();
                    if (graph.Operations.Count != inside) throw new Exception($"recording {round} has {graph.Operations.Count} operations, expected {inside}");
                    using var exec = graph.Instantiate();
                    exec.Launch(stream);
                    stream.Synchronize();
                }
        }
        finally { Volatile.Write(ref stop, true); beside.Join(); }
        if (failed != null) throw new Exception($"the other thread: {failed.Message}", failed);
        if (during == 0) throw new Exception("the other thread launched nothing during a recording: nothing was tested");
        accelerator.Synchronize();
        foreach (var (what, buffer, count) in new[] { ("recorded", data, rounds * inside), ("other", others, launched) })
        {
            var got = buffer.GetAsArray1D();
            for (int i = 0; i < length; i++)
                if (got[i] != count * (i + 1)) throw new Exception($"{what}: element {i} = {got[i]}, expected {count * (i + 1)}");
        }
        await Task.CompletedTask;
    });

    // While a chat recorded its step, a training in the same process allocated memory: the driver ended the process (BrainSpawn, 2026-12-29).
    // In the driver's global mode that happens to every thread and on every accelerator, so ILGPU does not use it any more.
    [TestMethod]
    public async Task CudaGraph_OtherThreadsWork_DuringARecording() => await RunTest(async accelerator =>
    {
        if (!CudaStream.SupportsGraphCapture)
            throw new UnsupportedTestException("The CUDA driver has no graph API");
        const int length = 4096, launches = 30, rounds = 15;
        using var context = Context.Create(builder => builder.Cuda().EnableAlgorithms());
        using var second = context.CreateCudaAccelerator(0);
        using var data = accelerator.Allocate1D<int>(length);
        using var stream = (CudaStream)accelerator.CreateStream();
        var kernel = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>>(FlushAddKernel);
        kernel(stream, (Index1D)length, data.View);
        stream.Synchronize();
        foreach (var mode in new[] { CudaStreamCaptureMode.ThreadLocal, CudaStreamCaptureMode.Global })
            foreach (var worker in new[] { accelerator, second })
            {
                bool recording = false, stop = false;
                int during = 0;
                Exception? failed = null;
                var beside = new Thread(() =>
                {
                    try
                    {
                        var host = Enumerable.Range(0, length).ToArray();
                        var add = worker.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(FlushAddKernel);
                        while (!Volatile.Read(ref stop))
                        {
                            bool now = Volatile.Read(ref recording);
                            using (var memory = worker.Allocate1D<int>(length))
                            using (var own = worker.CreateStream())
                            {
                                memory.View.CopyFromCPU(own, host);
                                own.Synchronize();
                                add((Index1D)length, memory.View);
                                worker.Synchronize();
                                var got = memory.GetAsArray1D();
                                for (int i = 0; i < length; i++) if (got[i] != 2 * i + 1) throw new Exception($"element {i} = {got[i]}, expected {2 * i + 1}");
                            }
                            if (now && Volatile.Read(ref recording)) Interlocked.Increment(ref during);
                        }
                    }
                    catch (Exception e) { failed = e; }
                });
                data.MemSetToZero(stream);
                stream.Synchronize();
                beside.Start();
                try
                {
                    for (int round = 0; round < rounds; round++)
                    {
                        stream.BeginCapture(mode);
                        Volatile.Write(ref recording, true);
                        for (int i = 0; i < launches; i++) { kernel(stream, (Index1D)length, data.View); if (i % 10 == 0) Thread.Sleep(1); }
                        Volatile.Write(ref recording, false);
                        using var graph = stream.EndCapture();
                        using var exec = graph.Instantiate();
                        exec.Launch(stream);
                        stream.Synchronize();
                    }
                }
                finally { Volatile.Write(ref stop, true); beside.Join(); }
                string where = $"{mode}, {(worker == accelerator ? "the same accelerator" : "another accelerator")}";
                if (failed != null) throw new Exception($"{where}: the other thread: {failed.Message}", failed);
                if (during == 0) throw new Exception($"{where}: the other thread did nothing during a recording: nothing was tested");
                var recorded = data.GetAsArray1D();
                for (int i = 0; i < length; i++)
                    if (recorded[i] != rounds * launches * (i + 1)) throw new Exception($"{where}: element {i} = {recorded[i]}, expected {rounds * launches * (i + 1)}");
            }
        await Task.CompletedTask;
    });

    // accelerator.Synchronize() of another thread is refused by the driver during a recording, which is lost with it. ILGPU waits for the streams one by
    // one then: it has to be a wait for all of them, one that was disposed with its work under way, too.
    [TestMethod]
    public async Task CudaGraph_WaitingForTheAccelerator_DuringARecording_WaitsForAll() => await RunTest(async accelerator =>
    {
        if (!CudaStream.SupportsGraphCapture)
            throw new UnsupportedTestException("The CUDA driver has no graph API");
        const int length = 1000, iterations = 1 << 25;
        using var data = accelerator.Allocate1D<int>(length);
        using var kept = accelerator.Allocate1D<int>(1);
        using var released = accelerator.Allocate1D<int>(1);
        using var stream = (CudaStream)accelerator.CreateStream();
        using var own = accelerator.CreateStream();
        var kernel = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>>(FlushAddKernel);
        var spin = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>, int>(SpinKernel);
        kernel(stream, (Index1D)length, data.View);
        spin(own, 1, kept.View, 1);
        accelerator.Synchronize();
        int expected = 0;
        for (int n = 0; n < iterations; n++) expected = (expected ^ n) * 16777619 + 1;
        foreach (bool disposed in new[] { false, true })
        {
            var buffer = disposed ? released : kept;
            data.MemSetToZero(); buffer.MemSetToZero();
            accelerator.Synchronize();
            int got = 0, before = 0;
            Exception? failed = null;
            stream.BeginCapture();
            kernel(stream, (Index1D)length, data.View);
            var other = new Thread(() =>
            {
                try
                {
                    var worker = disposed ? accelerator.CreateStream() : own;
                    spin(worker, 1, buffer.View, iterations);
                    worker.Flush();
                    if (disposed) worker.Dispose();
                    before = buffer.GetAsArray1D()[0];      // on the default stream, which does not wait for others
                    accelerator.Synchronize();
                    got = buffer.GetAsArray1D()[0];
                }
                catch (Exception e) { failed = e; }
            });
            other.Start();
            other.Join();
            kernel(stream, (Index1D)length, data.View);
            string where = disposed ? "a stream that was disposed" : "a stream";
            if (failed != null) throw new Exception($"{where}: {failed.Message}", failed);
            using var graph = stream.EndCapture();      // throws when the graph is invalid
            if (got != expected) throw new Exception($"{where}: {got} behind the wait, expected {expected}: it did not wait for its work");
            if (before == expected) throw new Exception($"{where}: the work was done before the wait: nothing was tested");
            using var exec = graph.Instantiate();
            exec.Launch(stream);
            stream.Synchronize();
            var recorded = data.GetAsArray1D();
            for (int i = 0; i < length; i++) if (recorded[i] != 2 * (i + 1)) throw new Exception($"{where}: element {i} = {recorded[i]}, expected {2 * (i + 1)}");
        }
        await Task.CompletedTask;
    });

    // What the driver ends the process for is an error on the recording thread, the recording goes on, and what is disposed meanwhile is released later.
    [TestMethod]
    public async Task CudaGraph_TheRecordingThread_GetsAnErrorInsteadOfACrash() => await RunTest(async accelerator =>
    {
        if (!CudaStream.SupportsGraphCapture)
            throw new UnsupportedTestException("The CUDA driver has no graph API");
        const int length = 1000;
        using var context = Context.Create(builder => builder.Cuda().EnableAlgorithms());
        using var second = context.CreateCudaAccelerator(0);
        using var data = accelerator.Allocate1D<int>(length);
        using var stream = (CudaStream)accelerator.CreateStream();
        var kernel = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>>(FlushAddKernel);
        kernel(stream, (Index1D)length, data.View);
        data.MemSetToZero(stream);
        accelerator.Synchronize();
        var pinned = GC.AllocateArray<byte>(8192, pinned: true);
        var address = System.Runtime.InteropServices.Marshal.UnsafeAddrOfPinnedArrayElement(pinned, 0);
        static void Refused(string what, Action action)
        {
            try { action(); }
            catch (Exception e) when (e.ToString().Contains("records a Cuda graph") || e.ToString().Contains("began the recording")) { return; }
            throw new Exception($"not refused: {what}");
        }
        foreach (var mode in new[] { CudaStreamCaptureMode.ThreadLocal, CudaStreamCaptureMode.Global })
        {
            data.MemSetToZero(stream);
            stream.Synchronize();
            var unused = accelerator.Allocate1D<int>(length);
            var unusedThere = second.Allocate1D<int>(length);
            var unusedStream = accelerator.CreateStream();
            long before = accelerator.NumberFinalizedObjects;
            stream.BeginCapture(mode);
            kernel(stream, (Index1D)length, data.View);
            Refused("an allocation", () => accelerator.Allocate1D<int>(length));
            Refused("an allocation on another accelerator", () => second.Allocate1D<int>(length));
            Refused("a wait for the stream", () => stream.Synchronize());
            Refused("a wait for the default stream", () => accelerator.DefaultStream.Synchronize());
            Refused("a wait for the accelerator", () => accelerator.Synchronize());
            Refused("a wait for another accelerator", () => second.Synchronize());
            Refused("a page lock", () => accelerator.CreatePageLockFromPinned<byte>(address, pinned.Length));
            unused.Dispose();
            unusedThere.Dispose();
            unusedStream.Dispose();
            if (accelerator.NumberFinalizedObjects - before < 2) throw new Exception("what was disposed is not waiting to be released");
            Exception? elsewhere = null;
            var other = new Thread(() => { try { Refused("the end on another thread", () => stream.EndCapture().Dispose()); } catch (Exception e) { elsewhere = e; } });
            other.Start();
            other.Join();
            if (elsewhere != null) throw elsewhere;
            Refused("an allocation after another thread tried to end the recording", () => accelerator.Allocate1D<int>(length));
            kernel(stream, (Index1D)length, data.View);
            using var graph = stream.EndCapture();      // throws when the graph is invalid
            using var exec = graph.Instantiate();
            exec.Launch(stream);
            exec.Launch(stream);
            stream.Synchronize();
            var got = data.GetAsArray1D();
            for (int i = 0; i < length; i++)
                if (got[i] != 4 * (i + 1)) throw new Exception($"{mode}: element {i} = {got[i]}, expected {4 * (i + 1)}");
            // a refused allocation leaves an object that the garbage collector finds at any time, also between the waits and the count: now
            GC.Collect();
            GC.WaitForPendingFinalizers();
            second.Synchronize();
            using (accelerator.Allocate1D<int>(length)) { }
            accelerator.Synchronize();
            if (accelerator.NumberFinalizedObjects != 0 || second.NumberFinalizedObjects != 0)
                throw new Exception($"{accelerator.NumberFinalizedObjects} and {second.NumberFinalizedObjects} objects were not released after the recording");
        }

        // a stream that is disposed while it records takes its recording along
        var left = (CudaStream)accelerator.CreateStream();
        left.BeginCapture();
        kernel(left, (Index1D)length, data.View);
        left.Dispose();
        using (var after = accelerator.Allocate1D<int>(length)) { after.MemSetToZero(); accelerator.Synchronize(); }
        await Task.CompletedTask;
    });

    // A marker that a graph records has no time, and to ask for it is an error: MeasureLaunches ended the process in cuEventQuery
    // (GeForce 940MX, driver 582.78, a chat whose decode steps are recorded). To wait for older markers meanwhile, as the
    // measurement does when a thousand are open, makes the graph invalid.
    [TestMethod]
    public async Task CudaGraph_RecordedWhileLaunchesAreMeasured() => await RunTest(async accelerator =>
    {
        if (!CudaStream.SupportsGraphCapture)
            throw new UnsupportedTestException("The CUDA driver has no graph API");
        const int length = 1000, before = 1000, inside = 40, replays = 3;
        using var data = accelerator.Allocate1D<int>(length);
        using var stream = (CudaStream)accelerator.CreateStream();
        using var other = (CudaStream)accelerator.CreateStream();
        using var otherData = accelerator.Allocate1D(new int[length]);
        var kernel = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>>(FlushAddKernel);
        kernel(stream, (Index1D)length, data.View);   // compiled and run once before the capture
        stream.Synchronize();
        foreach (var mode in new[] { CudaStreamCaptureMode.ThreadLocal, CudaStreamCaptureMode.Global })
            foreach (bool endInside in new[] { false, true })
            {
                string how = $"{mode}, the measurement ends {(endInside ? "during" : "after")} the recording";
                data.MemSetToZero(stream);
                stream.Synchronize();
                var measurement = accelerator.MeasureLaunches();
                CudaGraph graph;
                try
                {
                    for (int i = 0; i < before; i++) kernel(stream, (Index1D)length, data.View);
                    stream.BeginCapture(mode);
                    for (int i = 0; i < inside; i++) kernel(stream, (Index1D)length, data.View);
                    kernel(other, (Index1D)length, otherData.View);   // beside the recording, not in the graph
                    // no await: the thread that began a recording has to end it
                    bool refused = false;
                    try { measurement.TakeAsync().GetAwaiter().GetResult(); }
                    catch (InvalidOperationException) { refused = true; }
                    if (endInside) measurement.Dispose();
                    graph = stream.EndCapture();   // throws when the graph is invalid
                    if (!refused) throw new Exception($"{how}: the launches were taken during the recording");
                    kernel(stream, (Index1D)length, data.View);
                    if (!endInside)
                    {
                        var report = measurement.TakeAsync().GetAwaiter().GetResult();
                        if (report.Launches.Count != before + 1 || report.NotMeasured != inside + 1)
                            throw new Exception($"{how}: {report.Launches.Count} launches measured and {report.NotMeasured} not, expected {before + 1} and {inside + 1}");
                        if (report.Total <= TimeSpan.Zero || report.Launches.Any(launch => launch.Duration < TimeSpan.Zero)) throw new Exception($"{how}: a launch without a time");
                        if (!report.ToString().Contains($"{inside + 1} more not measured")) throw new Exception($"{how}: the text does not tell the launches without a time: {report}");
                        if (measurement.TakeAsync().GetAwaiter().GetResult() is { NotMeasured: not 0 } or { Launches.Count: not 0 }) throw new Exception($"{how}: launches were reported twice");
                    }
                }
                finally { measurement.Dispose(); }
                using (graph)
                {
                    using var exec = graph.Instantiate();
                    for (int r = 0; r < replays; r++) exec.Launch(stream);
                    stream.Synchronize();
                }
                other.Synchronize();
                var got = data.GetAsArray1D();
                for (int i = 0; i < length; i++)
                    if (got[i] != (before + 1 + replays * inside) * (i + 1)) throw new Exception($"{how}: element {i} = {got[i]}, expected {(before + 1 + replays * inside) * (i + 1)}");
            }
        await Task.CompletedTask;
    });

    [TestMethod]
    public async Task CudaGraph_AProfilingMarkerInARecording_IsRefused()
    {
        using var context = Context.Create(builder => builder.Cuda().Profiling());
        if (context.GetCudaDevices().Count == 0)
            throw new UnsupportedTestException("No CUDA devices found");
        if (!CudaStream.SupportsGraphCapture)
            throw new UnsupportedTestException("The CUDA driver has no graph API");
        using var accelerator = context.CreateCudaAccelerator(0);
        const int length = 1000;
        using var data = accelerator.Allocate1D(new int[length]);
        using var stream = (CudaStream)accelerator.CreateStream();
        var kernel = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>>(FlushAddKernel);
        kernel(stream, (Index1D)length, data.View);
        stream.Synchronize();
        stream.BeginCapture();
        kernel(stream, (Index1D)length, data.View);
        bool refused = false;
        try { stream.AddProfilingMarker().Dispose(); }
        catch (InvalidOperationException) { refused = true; }
        using var graph = stream.EndCapture();   // throws when the graph is invalid
        if (!refused) throw new Exception("a marker was put into a recording");
        using var exec = graph.Instantiate();
        // around the replay a marker is right: the time of the whole graph
        using var start = stream.AddProfilingMarker();
        exec.Launch(stream);
        using var end = stream.AddProfilingMarker();
        if (end - start <= TimeSpan.Zero) throw new Exception("the replay of the graph has no time");
        var got = data.GetAsArray1D();
        for (int i = 0; i < length; i++)
            if (got[i] != 2 * (i + 1)) throw new Exception($"element {i} = {got[i]}, expected {2 * (i + 1)}");
        await Task.CompletedTask;
    }

    [TestMethod]
    public async Task CudaGraph_OverlappingCopies_ReplayLikeMemmove() => await RunTest(async accelerator =>
    {
        if (!CudaStream.SupportsGraphCapture)
            throw new UnsupportedTestException("The CUDA driver has no graph API");
        const int length = 100_000, replays = 3;
        var host = new byte[length];
        for (int i = 0; i < length; i++) host[i] = (byte)(i * 31 + (i >> 8) * 17);
        using var buffer = accelerator.Allocate1D(host);
        using var stream = (CudaStream)accelerator.CreateStream();
        void Copy(int from, int to) => buffer.View.SubView(from, length - Math.Max(from, to)).CopyTo(stream, buffer.View.SubView(to, length - Math.Max(from, to)));
        void HostCopy(int from, int to) => Buffer.BlockCopy(host, from, host, to, length - Math.Max(from, to));
        void Check(string what)
        {
            stream.Synchronize();
            var got = buffer.GetAsArray1D();
            for (int i = 0; i < length; i++)
                if (got[i] != host[i]) throw new Exception($"{what}: byte {i} = {got[i]}, expected {host[i]}");
        }
        for (int pass = 0; pass < 2; pass++)
        {
            string how = pass == 0 ? "no scratch buffer" : "scratch buffer";
            stream.BeginCapture();
            Copy(0, 700);
            Copy(1500, 0);
            using var graph = stream.EndCapture();
            Check($"after the capture, {how}"); // nothing ran
            using var exec = graph.Instantiate();
            for (int r = 0; r < replays; r++)
            {
                exec.Launch(stream);
                HostCopy(0, 700);
                HostCopy(1500, 0);
            }
            Check($"{replays} replays, {how}");
            Copy(0, 300); // allocates the scratch buffer for the second pass
            HostCopy(0, 300);
            Check("outside a capture");
        }
        await Task.CompletedTask;
    });

    static void StepRowKernel(Index1D i, ArrayView<int> state, ArrayView<int> row, byte add, int position, double factor) =>
        row[i] = state[i] * 31 + position * 7 + i + add + (int)(factor * position);

    static void StepReadKernel(Index1D i, ArrayView<int> store, ArrayView<int> state, int width, int rows)
    {
        int x = state[i] + rows;
        for (int r = 0; r < rows; r++) x = (x ^ store[r * width + i]) * 16777619 + r;
        state[i] = x;
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    static unsafe int DirtyStack(int seed) { byte* p = stackalloc byte[4096]; for (int i = 0; i < 4096; i++) p[i] = (byte)(seed + i * 13); int s = 0; for (int i = 0; i < 4096; i += 97) s += p[i]; return s; }

    // A step as a language model writes a token: a kernel that takes the position, a copy of the new row into the store, a kernel that reads all rows so far. Recorded at two neighbouring positions; what differs
    // between the two is continued for all further ones. Every replay has to leave the bits of the ordinary launches, also when several are launched before the first has run.
    [TestMethod]
    public async Task CudaGraph_ChangedOperations_MatchOrdinaryLaunches() => await RunTest(async accelerator =>
    {
        if (!CudaStream.SupportsGraphCapture || !CudaGraphExec.SupportsChanges)
            throw new UnsupportedTestException("The CUDA driver cannot change operations of a graph");
        const int width = 5000, positions = 40, first = 3;
        using var stream = (CudaStream)accelerator.CreateStream();
        using var state = accelerator.Allocate1D<int>(width);
        using var row = accelerator.Allocate1D<int>(width);
        using var store = accelerator.Allocate1D<int>(width * positions);
        var write = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>, ArrayView<int>, byte, int, double>(StepRowKernel);
        var read = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>, ArrayView<int>, int, int>(StepReadKernel);
        void Step(int position)
        {
            write(stream, width, state.View, row.View, 5, position, 1.5);
            row.View.CopyTo(stream, store.View.SubView(position * width, width));
            read(stream, width, store.View, state.View, width, position + 1);
        }
        void Start() { state.MemSetToZero(stream); row.MemSetToZero(stream); store.MemSetToZero(stream); for (int p = 0; p < first; p++) Step(p); stream.Synchronize(); }
        int[] Result() { stream.Synchronize(); return state.GetAsArray1D().Concat(store.GetAsArray1D()).ToArray(); }

        Start();
        for (int p = first; p < positions; p++) Step(p);
        var expected = Result();

        CudaGraph Record(int position)
        {
            stream.BeginCapture(CudaStreamCaptureMode.ThreadLocal, true);
            DirtyStack(position);
            Step(position);
            return stream.EndCapture();
        }
        using var graph = Record(first);
        using var next = Record(first + 1);
        var a = graph.Operations; var b = next.Operations;
        var kinds = string.Join(", ", a.Select(o => o.Kind));
        if (kinds != "Launch, Copy, Launch") throw new Exception($"recorded: {kinds}");
        long rowBytes = width * sizeof(int), storeAddress = store.NativePtr.ToInt64();
        if (a[1].Target != storeAddress + first * rowBytes || b[1].Target != a[1].Target + rowBytes || a[1].Source != row.NativePtr.ToInt64() || a[1].LengthInBytes != rowBytes)
            throw new Exception($"the copy: {a[1].Source} -> {a[1].Target}, {a[1].LengthInBytes} bytes");

        // the 32 bit words that differ, and by how much a step
        var changes = new List<(int Operation, int Offset, int Value, int Slope)>();
        foreach (int k in new[] { 0, 2 })
        {
            byte[] x = a[k].Arguments.ToArray(), y = b[k].Arguments.ToArray();
            if (x.Length != y.Length || a[k].GridDim != b[k].GridDim || a[k].Kernel != b[k].Kernel) throw new Exception($"operation {k} is not the same launch in both recordings");
            for (int o = 0; o + 4 <= x.Length; o += 4)
                if (BitConverter.ToInt32(x, o) is var v && BitConverter.ToInt32(y, o) is var w && v != w) changes.Add((k, o, v, w - v));
        }
        if (changes.Count != 2 || changes.Any(c => c.Slope != 1) || changes[0].Value != first || changes[1].Value != first + 1)
            throw new Exception($"changed words: {string.Join(", ", changes)}; expected the position and the number of rows");

        using var exec = graph.Instantiate();
        foreach (bool wait in new[] { true, false })
        {
            Start();
            for (int p = first; p < positions; p++)
            {
                foreach (var (k, offset, value, slope) in changes)
                {
                    var bytes = a[k].Arguments.ToArray();
                    BitConverter.TryWriteBytes(bytes.AsSpan(offset), value + slope * (p - first));
                    exec.SetLaunch(a[k], bytes);
                }
                exec.SetCopy(a[1], storeAddress + p * rowBytes, a[1].Source, rowBytes);
                exec.Launch(stream);
                if (wait) stream.Synchronize();
            }
            var got = Result();
            for (int i = 0; i < got.Length; i++)
                if (got[i] != expected[i]) throw new Exception($"{(wait ? "one by one" : "all launched at once")}: value {i} = {got[i]}, expected {expected[i]}");
        }
        await Task.CompletedTask;
    });

    static void GroupMarkKernel(ArrayView<int> output, int mark) => output[Grid.GlobalIndex.X] = mark + Grid.IdxX;

    // Another number of groups, a changed fill's neighbour, a forked stream, and what has to be refused.
    [TestMethod]
    public async Task CudaGraph_Operations_AreListedAndGuarded() => await RunTest(async accelerator =>
    {
        if (!CudaStream.SupportsGraphCapture || !CudaGraphExec.SupportsChanges)
            throw new UnsupportedTestException("The CUDA driver cannot change operations of a graph");
        const int group = 64, most = 16;
        using var main = (CudaStream)accelerator.CreateStream();
        using var side = (CudaStream)accelerator.CreateStream();
        using var one = accelerator.Allocate1D<int>(group * most);
        using var two = accelerator.Allocate1D<int>(group * most);
        var mark = accelerator.LoadKernel<ArrayView<int>, int>(GroupMarkKernel);
        mark(main, new KernelConfig(1, group), one.View, 0); mark(side, new KernelConfig(1, group), two.View, 0); side.Synchronize();
        one.MemSetToZero(main); two.MemSetToZero(main); main.Synchronize();

        main.BeginCapture(CudaStreamCaptureMode.Global, true);
        one.MemSetToZero(main);
        side.WaitFor(main);
        mark(main, new KernelConfig(4, group), one.View, 100);
        mark(side, new KernelConfig(4, group), two.View, 200);
        main.WaitFor(side);
        two.View.SubView(0, group).CopyTo(main, one.View.SubView(group * (most - 1), group));
        using var graph = main.EndCapture();
        var list = graph.Operations;
        var kinds = string.Join(", ", list.Select(o => o.Kind));
        if (kinds != "Fill, Launch, Launch, Copy") throw new Exception($"recorded: {kinds}");
        if (list.Select(o => o.NodePtr).Distinct().Count() != 4 || list.Any(o => o.NodePtr == IntPtr.Zero)) throw new Exception("operations share a node");
        if (list[1].GridDim != new Index3D(4, 1, 1) || list[1].GroupDim != new Index3D(group, 1, 1)) throw new Exception($"{list[1].GridDim} groups of {list[1].GroupDim}");
        mark(side, new KernelConfig(1, group), two.View, 0);      // the recording is over for the other stream, too
        side.Synchronize();
        if (graph.Operations.Count != 4) throw new Exception("a launch after the end was added");

        using var exec = graph.Instantiate();
        exec.SetLaunch(list[1], new Index3D(9, 1, 1), list[1].Arguments.Span);
        exec.Launch(main);
        main.Synchronize();
        var got = one.GetAsArray1D(); var other = two.GetAsArray1D();
        for (int i = 0; i < got.Length; i++)
        {
            int expected = i < 9 * group ? 100 + i / group : i >= group * (most - 1) ? 200 : 0;
            if (got[i] != expected) throw new Exception($"value {i} = {got[i]}, expected {expected}");
            if (i < 4 * group && other[i] != 200 + i / group) throw new Exception($"the forked launch: value {i} = {other[i]}");
        }

        main.BeginCapture();
        mark(main, new KernelConfig(1, group), one.View, 1);
        using var plain = main.EndCapture();
        if (plain.Operations.Count != 0) throw new Exception("operations were kept without being asked for");
        using var plainExec = plain.Instantiate();
        static void Refused<T>(string what, Action action) where T : Exception
        {
            try { action(); } catch (T) { return; }
            throw new Exception($"not refused: {what}");
        }
        long target = list[3].Target, source = list[3].Source, length = list[3].LengthInBytes;
        Refused<ArgumentException>("an operation of another graph", () => plainExec.SetLaunch(list[1], list[1].Arguments.Span));
        Refused<ArgumentException>("too few bytes", () => exec.SetLaunch(list[1], list[1].Arguments.Span[..^4]));
        Refused<ArgumentException>("a copy as a launch", () => exec.SetLaunch(list[3], default));
        Refused<ArgumentException>("a fill as a copy", () => exec.SetCopy(list[0], target, source, length));
        Refused<ArgumentException>("overlapping ranges", () => exec.SetCopy(list[3], source + 4, source, length));
        Refused<ArgumentOutOfRangeException>("an empty copy", () => exec.SetCopy(list[3], target, source, 0));
        Refused<ArgumentOutOfRangeException>("no groups", () => exec.SetLaunch(list[1], new Index3D(0, 1, 1), list[1].Arguments.Span));
        graph.Dispose();
        Refused<ObjectDisposedException>("a graph that is gone", () => exec.SetLaunch(list[1], list[1].Arguments.Span));
        await Task.CompletedTask;
    });

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    static void AbandonBuffers(Accelerator accelerator) { for (int i = 0; i < 4; i++) accelerator.Allocate1D<byte>(1 << 20); }

    static void SpinKernel(Index1D i, ArrayView<int> output, int iterations)
    {
        int x = output[i];
        for (int n = 0; n < iterations; n++) x = (x ^ n) * 16777619 + 1;
        output[i] = x;
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    static void LaunchAndForget(Accelerator accelerator, AcceleratorStream stream, ArrayView<int> output, int iterations) =>
        accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>, int>(SpinKernel)(stream, 1, output, iterations);

    // A kernel that is loaded for one launch and forgotten (ILGPU.ML's LeakyReLU did that) is collected while the launch still waits. It must
    // not be unloaded when another stream is synchronized, only when its own is done.
    [TestMethod]
    public async Task FinalizedObjects_AKernelStaysUntilItsLaunchIsDone() => await RunTest(async accelerator =>
    {
        using var output = accelerator.Allocate1D<int>(1);
        using var other = (CudaStream)accelerator.CreateStream();
        var isBusy = typeof(Accelerator).GetMethod("IsBusy", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!;
        accelerator.MaxNumberOfKeptKernels = 0; // it is loaded more than once here
        output.MemSetToZero();
        accelerator.Synchronize();
        int expected = 0;
        for (int iterations = 1 << 23; iterations <= 1 << 26; iterations *= 2)
        {
            LaunchAndForget(accelerator, other, output.View, iterations);
            for (int n = 0; n < iterations; n++) expected = (expected ^ n) * 16777619 + 1;
            LaunchAndForget(accelerator, other, output.View, iterations);
            for (int n = 0; n < iterations; n++) expected = (expected ^ n) * 16777619 + 1;
            CollectAndFinalize("a kernel");
            int before = accelerator.NumberFinalizedObjects;
            accelerator.DefaultStream.Synchronize();
            int after = accelerator.NumberFinalizedObjects;
            bool stillBusy = (bool)isBusy.Invoke(accelerator, new object[] { other })!; // it was at both counts, then
            other.Synchronize();
            int atTheEnd = accelerator.NumberFinalizedObjects;
            var got = output.GetAsArray1D()[0];
            if (got != expected) throw new Exception($"{iterations} iterations: {got}, expected {expected}");
            if (!stillBusy) continue;
            if (before < 1) throw new Exception("the kernel was not collected: this did not test what it names");
            if (after != before) throw new Exception($"{before - after} of {before} objects were released while a stream was busy");
            if (atTheEnd != 0) throw new Exception($"{atTheEnd} objects are left after the stream was done");
            return;
        }
        await Task.CompletedTask;
        // releasing the kernel too early shows here as well: the driver unloads it only after its launch, so the synchronization of the default stream waits for the other one
        throw new Exception("the other stream was never busy any more after the default stream's synchronization: that waited for its launch (a kernel released too early does), or no launch took long enough");
    });

    // A buffer that is collected while a stream records a graph: a cuMemFree of its finalizer destroys a capture in global mode, whatever
    // thread it comes from. It is released after the capture.
    [TestMethod]
    public async Task CudaGraph_FinalizersDuringACapture_DoNotDestroyIt() => await RunTest(async accelerator =>
    {
        if (!CudaStream.SupportsGraphCapture)
            throw new UnsupportedTestException("The CUDA driver has no graph API");
        const int length = 4096;
        var host = new byte[length];
        for (int i = 0; i < length; i++) host[i] = (byte)(i * 31 + 7);
        using var source = accelerator.Allocate1D(host);
        using var target = accelerator.Allocate1D<byte>(length);
        using var stream = (CudaStream)accelerator.CreateStream();
        target.MemSetToZero();
        accelerator.Synchronize();
        AbandonBuffers(accelerator);
        stream.BeginCapture(CudaStreamCaptureMode.Global);
        source.View.CopyTo(stream, target.View);
        for (int round = 0; round < 3; round++) { GC.Collect(); GC.WaitForPendingFinalizers(); }
        using var graph = stream.EndCapture();
        if (accelerator.NumberFinalizedObjects < 1) throw new Exception("nothing was collected during the capture: this did not test what it names");
        using var exec = graph.Instantiate();
        exec.Launch(stream);
        stream.Synchronize();
        var got = target.GetAsArray1D();
        for (int i = 0; i < length; i++)
            if (got[i] != host[i]) throw new Exception($"byte {i} = {got[i]}, expected {host[i]}");
        if (accelerator.NumberFinalizedObjects != 0) throw new Exception($"{accelerator.NumberFinalizedObjects} objects were not released after the capture");
        await Task.CompletedTask;
    });

    // CudaStream.WaitFor as fork / join inside a graph capture (Tuvok 2026-11-10: two independent GEMVs of a decode
    // layer as parallel graph branches). Fork: the side stream waits on the capturing stream and joins its capture.
    // Join: the capturing stream waits on the side stream before EndCapture. Each replay must run BOTH branches and then
    // the sum; a side launch that was not captured would run once during capture instead (b = 1 for every replay count).
    [TestMethod]
    public async Task CudaGraph_ForkJoinCapture_BothBranchesReplay() => await RunTest(async accelerator =>
    {
        if (!CudaStream.SupportsGraphCapture)
            throw new UnsupportedTestException("The CUDA driver has no graph API");
        const int n = 4096, replays = 5;
        using var main = (CudaStream)accelerator.CreateStream();
        using var side = (CudaStream)accelerator.CreateStream();
        var add = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>, int>(ForkAddKernel);
        var sum = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(ForkJoinSumKernel);
        using var a = accelerator.Allocate1D<int>(n);
        using var b = accelerator.Allocate1D<int>(n);
        using var s = accelerator.Allocate1D<int>(n);
        // warm-up (JIT + module load) so the capture allocates nothing, then zero everything
        add(main, n, a.View, 0);
        add(side, n, b.View, 0);
        sum(main, n, a.View, b.View, s.View);
        a.MemSetToZero(main);
        b.MemSetToZero(main);
        s.MemSetToZero(main);
        main.Synchronize();

        main.BeginCapture();
        side.WaitFor(main);               // fork
        add(main, n, a.View, 2);          // branch 1
        add(side, n, b.View, 1);          // branch 2
        main.WaitFor(side);               // join
        sum(main, n, a.View, b.View, s.View);
        using var graph = main.EndCapture();
        main.Synchronize();
        side.Synchronize();
        var afterCapture = b.GetAsArray1D();
        if (afterCapture[0] != 0 || afterCapture[n - 1] != 0)
            throw new Exception($"the side branch ran during capture (b = {afterCapture[0]}): it was not captured");

        using var exec = graph.Instantiate();
        for (int r = 0; r < replays; r++)
            exec.Launch(main);
        main.Synchronize();
        var got = s.GetAsArray1D();
        for (int i = 0; i < n; i++)
            if (got[i] != 3 * replays)
                throw new Exception($"sum[{i}] = {got[i]} after {replays} replays, expected {3 * replays} (a = 2 and b = 1 per replay)");

        // outside a capture: an ordinary cross-stream dependency (side writes, main reads after WaitFor)
        b.MemSetToZero(side);
        add(side, n, b.View, 7);
        main.WaitFor(side);
        sum(main, n, a.View, b.View, s.View);
        main.Synchronize();
        var plain = s.GetAsArray1D();
        if (plain[0] != 2 * replays + 7 || plain[n - 1] != 2 * replays + 7)
            throw new Exception($"WaitFor outside a capture: sum = {plain[0]}, expected {2 * replays + 7}");
        await Task.CompletedTask;
    });

    protected override Task<(Context context, Accelerator accelerator)> CreateAcceleratorAsync()
    {
        var context = Context.Create(builder => builder.AllAccelerators().EnableAlgorithms());
        var cudaDevices = context.GetCudaDevices();
        if (cudaDevices.Count == 0)
        {
            context.Dispose();
            throw new UnsupportedTestException("No CUDA devices found");
        }
        var accelerator = cudaDevices[0].CreateAccelerator(context);
        return Task.FromResult<(Context, Accelerator)>((context, accelerator));
    }

    // cuDriverGetVersion can report a newer CUDA than the driver's PTX JIT accepts
    // (430.x reports 10.2 but its JIT stops at PTX ISA 6.4); the accelerator must end up
    // on an ISA the driver actually loads.
    [TestMethod]
    public async Task Tests_PTX_AcceleratorInstructionSet_IsAcceptedByDriverJit() =>
        await RunTest(async accelerator =>
    {
        var cuda = (CudaAccelerator)accelerator;
        cuda.Bind();
        var ptx = $".version {cuda.InstructionSet}\n" +
            $".target {cuda.Architecture.ToString().ToLowerInvariant()}\n" +
            ".address_size 64\n";
        var error = CudaAPI.CurrentAPI.LoadModule(out var module, ptx, out var log);
        if (error == CudaError.CUDA_SUCCESS)
            CudaAPI.CurrentAPI.DestroyModule(module);
        else
            throw new Exception(
                $"driver JIT rejected the accelerator's PTX ISA {cuda.InstructionSet} ({error}): {log}");
        await Task.CompletedTask;
    });

    // Half arithmetic and compares on hostile bit patterns against System.Half (IEEE, RNE).
    // Devices below sm_53 have no f16 arithmetic and run this through PTXFloat16Emulation;
    // native devices run the same kernel on the real instructions.
    static void HalfHostileOpsKernel(
        Index1D idx,
        ArrayView<global::ILGPU.Half> a,
        ArrayView<global::ILGPU.Half> b,
        ArrayView<global::ILGPU.Half> sum,
        ArrayView<global::ILGPU.Half> difference,
        ArrayView<global::ILGPU.Half> product,
        ArrayView<int> flags)
    {
        var x = a[idx];
        var y = b[idx];
        sum[idx] = x + y;
        difference[idx] = x - y;
        product[idx] = x * y;
        int f = 0;
        if (x < y) f |= 1;
        if (x <= y) f |= 2;
        if (x == y) f |= 4;
        if (x != y) f |= 8;
        flags[idx] = f;
    }

    [TestMethod]
    public async Task Tests_PTX_Float16_ArithmeticAndCompare_MatchCpuOracle() =>
        await RunTest(async accelerator =>
    {
        // +0, -0, min/max subnormal, min normal, 1, -1, 1+2^-10, 2^-11 (exact tie against 1),
        // 2^-24 (below the tie), max finite, +inf, -inf, two NaNs, 1/3, 2048.
        ushort[] patterns =
        {
            0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x3C00, 0xBC00, 0x3C01,
            0x1000, 0x0100, 0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0xFE01, 0x3555, 0x6800,
        };
        int n = patterns.Length * patterns.Length;
        var left = new global::ILGPU.Half[n];
        var right = new global::ILGPU.Half[n];
        for (int i = 0; i < patterns.Length; i++)
        for (int j = 0; j < patterns.Length; j++)
        {
            left[i * patterns.Length + j] = global::ILGPU.Half.FromRawBits(patterns[i]);
            right[i * patterns.Length + j] = global::ILGPU.Half.FromRawBits(patterns[j]);
        }
        using var aBuf = accelerator.Allocate1D(left);
        using var bBuf = accelerator.Allocate1D(right);
        using var sumBuf = accelerator.Allocate1D<global::ILGPU.Half>(n);
        using var diffBuf = accelerator.Allocate1D<global::ILGPU.Half>(n);
        using var prodBuf = accelerator.Allocate1D<global::ILGPU.Half>(n);
        using var flagBuf = accelerator.Allocate1D<int>(n);
        var kernel = accelerator.LoadAutoGroupedStreamKernel<
            Index1D,
            ArrayView<global::ILGPU.Half>, ArrayView<global::ILGPU.Half>,
            ArrayView<global::ILGPU.Half>, ArrayView<global::ILGPU.Half>,
            ArrayView<global::ILGPU.Half>, ArrayView<int>>(HalfHostileOpsKernel);
        kernel((Index1D)n, aBuf.View, bBuf.View, sumBuf.View, diffBuf.View, prodBuf.View,
            flagBuf.View);
        await accelerator.SynchronizeAsync();
        var sum = await sumBuf.CopyToHostAsync<global::ILGPU.Half>();
        var diff = await diffBuf.CopyToHostAsync<global::ILGPU.Half>();
        var prod = await prodBuf.CopyToHostAsync<global::ILGPU.Half>();
        var flags = await flagBuf.CopyToHostAsync<int>();

        var errors = new List<string>();
        void Check(string op, int k, ushort expected, global::ILGPU.Half actual)
        {
            // Any NaN matches any NaN; everything else must match bit for bit (incl. -0).
            bool ok = ExactHalfOracle.IsNaN(expected)
                ? ExactHalfOracle.IsNaN(actual.RawValue)
                : actual.RawValue == expected;
            if (!ok && errors.Count < 8)
                errors.Add($"{op}(0x{patterns[k / patterns.Length]:X4}, " +
                    $"0x{patterns[k % patterns.Length]:X4}): expected " +
                    $"0x{expected:X4}, got 0x{actual.RawValue:X4}");
        }
        for (int k = 0; k < n; k++)
        {
            ushort xb = patterns[k / patterns.Length];
            ushort yb = patterns[k % patterns.Length];
            var x = BitConverter.UInt16BitsToHalf(xb);
            var y = BitConverter.UInt16BitsToHalf(yb);
            Check("add", k, ExactHalfOracle.Add(xb, yb), sum[k]);
            Check("sub", k, ExactHalfOracle.Sub(xb, yb), diff[k]);
            Check("mul", k, ExactHalfOracle.Mul(xb, yb), prod[k]);
            int expectedFlags = (x < y ? 1 : 0) | (x <= y ? 2 : 0) | (x == y ? 4 : 0)
                | (x != y ? 8 : 0);
            if (flags[k] != expectedFlags && errors.Count < 8)
                errors.Add($"compare(0x{patterns[k / patterns.Length]:X4}, " +
                    $"0x{patterns[k % patterns.Length]:X4}): expected flags {expectedFlags}, " +
                    $"got {flags[k]}");
        }
        if (errors.Count > 0)
            throw new Exception("Half ops differ from the CPU oracle: " +
                string.Join("; ", errors));
    });

    // Hostile bit patterns for the three-operand and fast-math tests: signed zeros,
    // subnormals (incl. 2^-15), exact ties against 1.0, a product that cancels against
    // -(1+2^-9) into a subnormal, max finite, infinities and NaNs.
    static readonly ushort[] HostilePatterns =
    {
        0x0000, 0x8000, 0x0001, 0x03FF, 0x0200, 0x0400, 0x3C00, 0xBC00, 0x3C01, 0x3C02,
        0xBC02, 0x1000, 0x0100, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x3555, 0x6800,
    };

    // fma.rn.f16 as inline PTX: no public Half API reaches that instruction (FmaFP32 is a
    // managed f32 body on every architecture), so this is the only way to run the rewrite.
    // The helper keeps a .func in the module, which the rewrite has to cover as well.
    [System.Runtime.CompilerServices.MethodImpl(
        System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    static ushort HalfFmaHelper(ushort a, ushort b, ushort c)
    {
        CudaAsm.Emit("fma.rn.f16 %0, %1, %2, %3;", out ushort result, a, b, c);
        return result;
    }

    static void HalfFmaKernel(
        Index1D idx,
        ArrayView<ushort> a,
        ArrayView<ushort> b,
        ArrayView<ushort> c,
        ArrayView<ushort> inlined,
        ArrayView<ushort> viaHelper)
    {
        ushort x = a[idx], y = b[idx], z = c[idx];
        CudaAsm.Emit("fma.rn.f16 %0, %1, %2, %3;", out ushort result, x, y, z);
        inlined[idx] = result;
        viaHelper[idx] = HalfFmaHelper(x, y, z);
    }

    [TestMethod]
    public async Task Tests_PTX_Float16_Fma_MatchesExactOracle() =>
        await RunTest(async accelerator =>
    {
        // Every triple of the hostile patterns; the oracle rounds a*b+c once, exactly.
        int p = HostilePatterns.Length;
        var triples = new List<(ushort A, ushort B, ushort C)>();
        for (int i = 0; i < p * p * p; i++)
            triples.Add((HostilePatterns[i / (p * p)], HostilePatterns[i / p % p],
                HostilePatterns[i % p]));
        // Double-rounding traps: the exact sum is a hair (2^-26, below what f32 holds next to
        // 1.0) off an f16 tie. Rounding the sum through f32 lands exactly on the tie and then
        // rounds to even, which is the wrong neighbour for these. 99 * 331 = 2^15 + 1 and
        // 217 * 151 = 2^15 - 1, so the products are 2^-11 + 2^-26 and 2^-11 - 2^-26.
        static ushort Bits(float v) => BitConverter.HalfToUInt16Bits((System.Half)v);
        const float Q = 1f / 8192f; // 2^-13
        foreach (var (x, y, z) in new[]
        {
            (99 * Q, 331 * Q, 1f),            // 1 + 2^-11 + 2^-26: above the tie, up is right
            (217 * Q, 151 * Q, 1f + 1f / 1024), // 1 + 2^-10 + 2^-11 - 2^-26: below, down is right
        })
        {
            triples.Add((Bits(x), Bits(y), Bits(z)));
            triples.Add((Bits(-x), Bits(y), Bits(-z)));
        }
        int n = triples.Count;
        var a = new ushort[n];
        var b = new ushort[n];
        var c = new ushort[n];
        for (int i = 0; i < n; i++)
        {
            a[i] = triples[i].A;
            b[i] = triples[i].B;
            c[i] = triples[i].C;
        }
        using var aBuf = accelerator.Allocate1D(a);
        using var bBuf = accelerator.Allocate1D(b);
        using var cBuf = accelerator.Allocate1D(c);
        using var inlinedBuf = accelerator.Allocate1D<ushort>(n);
        using var helperBuf = accelerator.Allocate1D<ushort>(n);
        var kernel = accelerator.LoadAutoGroupedStreamKernel<
            Index1D,
            ArrayView<ushort>, ArrayView<ushort>, ArrayView<ushort>,
            ArrayView<ushort>, ArrayView<ushort>>(HalfFmaKernel);
        kernel((Index1D)n, aBuf.View, bBuf.View, cBuf.View, inlinedBuf.View, helperBuf.View);
        await accelerator.SynchronizeAsync();
        var inlined = await inlinedBuf.CopyToHostAsync<ushort>();
        var viaHelper = await helperBuf.CopyToHostAsync<ushort>();

        var errors = new List<string>();
        for (int i = 0; i < n; i++)
        {
            ushort expected = ExactHalfOracle.Fma(a[i], b[i], c[i]);
            foreach (var (name, actual) in new[] { ("inline", inlined[i]), ("helper", viaHelper[i]) })
            {
                bool ok = ExactHalfOracle.IsNaN(expected)
                    ? ExactHalfOracle.IsNaN(actual)
                    : actual == expected;
                if (!ok && errors.Count < 8)
                    errors.Add($"fma {name}(0x{a[i]:X4}, 0x{b[i]:X4}, 0x{c[i]:X4}): " +
                        $"expected 0x{expected:X4}, got 0x{actual:X4}");
            }
        }
        if (errors.Count > 0)
            throw new Exception("Half fma differs from the exact oracle: " +
                string.Join("; ", errors));
    });

    // The real f16 PTX instructions (plain and .ftz), written as inline PTX: Half's operators
    // compute in f32 and never emit them, so this is what exercises the add/sub/mul/min/max
    // rewrite. Each op sits on its own line, as the rewrite works line by line.
    static void HalfInlineArithmeticKernel(
        Index1D idx, ArrayView<ushort> a, ArrayView<ushort> b, ArrayView<ushort> o)
    {
        ushort x = a[idx], y = b[idx];
        CudaAsm.Emit("add.f16 %0, %1, %2;", out ushort add, x, y);
        CudaAsm.Emit("sub.f16 %0, %1, %2;", out ushort sub, x, y);
        CudaAsm.Emit("mul.f16 %0, %1, %2;", out ushort mul, x, y);
        CudaAsm.Emit("add.ftz.f16 %0, %1, %2;", out ushort addFtz, x, y);
        CudaAsm.Emit("sub.ftz.f16 %0, %1, %2;", out ushort subFtz, x, y);
        CudaAsm.Emit("mul.ftz.f16 %0, %1, %2;", out ushort mulFtz, x, y);
        int i = idx * 6;
        o[i] = add;
        o[i + 1] = sub;
        o[i + 2] = mul;
        o[i + 3] = addFtz;
        o[i + 4] = subFtz;
        o[i + 5] = mulFtz;
    }

    // min.f16 / max.f16 are native only from sm_80 (and sm_53+ below that fails in ptxas), so
    // they run in their own kernel that the test skips on such devices.
    static void HalfInlineMinMaxKernel(
        Index1D idx, ArrayView<ushort> a, ArrayView<ushort> b, ArrayView<ushort> o)
    {
        ushort x = a[idx], y = b[idx];
        CudaAsm.Emit("min.f16 %0, %1, %2;", out ushort min, x, y);
        CudaAsm.Emit("max.f16 %0, %1, %2;", out ushort max, x, y);
        CudaAsm.Emit("min.ftz.f16 %0, %1, %2;", out ushort minFtz, x, y);
        CudaAsm.Emit("max.ftz.f16 %0, %1, %2;", out ushort maxFtz, x, y);
        int i = idx * 4;
        o[i] = min;
        o[i + 1] = max;
        o[i + 2] = minFtz;
        o[i + 3] = maxFtz;
    }

    [TestMethod]
    public async Task Tests_PTX_Float16_InlineInstructions_MatchExactOracle() =>
        await RunTest(async accelerator =>
    {
        var cuda = (CudaAccelerator)accelerator;
        int p = HostilePatterns.Length;
        int n = p * p;
        var a = new ushort[n];
        var b = new ushort[n];
        for (int i = 0; i < n; i++)
        {
            a[i] = HostilePatterns[i / p];
            b[i] = HostilePatterns[i % p];
        }
        using var aBuf = accelerator.Allocate1D(a);
        using var bBuf = accelerator.Allocate1D(b);

        var errors = new List<string>();
        void Check(string op, int i, ushort expected, ushort actual)
        {
            bool ok = ExactHalfOracle.IsNaN(expected)
                ? ExactHalfOracle.IsNaN(actual)
                : actual == expected;
            if (!ok && errors.Count < 8)
                errors.Add($"{op}(0x{a[i]:X4}, 0x{b[i]:X4}): expected 0x{expected:X4}, " +
                    $"got 0x{actual:X4}");
        }

        using (var outBuf = accelerator.Allocate1D<ushort>(n * 6))
        {
            var kernel = accelerator.LoadAutoGroupedStreamKernel<
                Index1D, ArrayView<ushort>, ArrayView<ushort>, ArrayView<ushort>>(
                HalfInlineArithmeticKernel);
            kernel((Index1D)n, aBuf.View, bBuf.View, outBuf.View);
            await accelerator.SynchronizeAsync();
            var o = await outBuf.CopyToHostAsync<ushort>();
            for (int i = 0; i < n; i++)
            {
                Check("add", i, ExactHalfOracle.Add(a[i], b[i]), o[i * 6]);
                Check("sub", i, ExactHalfOracle.Sub(a[i], b[i]), o[i * 6 + 1]);
                Check("mul", i, ExactHalfOracle.Mul(a[i], b[i]), o[i * 6 + 2]);
                Check("add.ftz", i, ExactHalfOracle.Add(a[i], b[i], true), o[i * 6 + 3]);
                Check("sub.ftz", i, ExactHalfOracle.Sub(a[i], b[i], true), o[i * 6 + 4]);
                Check("mul.ftz", i, ExactHalfOracle.Mul(a[i], b[i], true), o[i * 6 + 5]);
            }
        }

        bool minMaxNative = cuda.Capabilities.Float16Native
            && cuda.Architecture < CudaArchitecture.SM_80;
        if (!minMaxNative)
        {
            using var outBuf = accelerator.Allocate1D<ushort>(n * 4);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<
                Index1D, ArrayView<ushort>, ArrayView<ushort>, ArrayView<ushort>>(
                HalfInlineMinMaxKernel);
            kernel((Index1D)n, aBuf.View, bBuf.View, outBuf.View);
            await accelerator.SynchronizeAsync();
            var o = await outBuf.CopyToHostAsync<ushort>();
            for (int i = 0; i < n; i++)
            {
                Check("min", i, ExactHalfOracle.Min(a[i], b[i]), o[i * 4]);
                Check("max", i, ExactHalfOracle.Max(a[i], b[i]), o[i * 4 + 1]);
                Check("min.ftz", i, ExactHalfOracle.Min(a[i], b[i], true), o[i * 4 + 2]);
                Check("max.ftz", i, ExactHalfOracle.Max(a[i], b[i], true), o[i * 4 + 3]);
            }
        }
        if (errors.Count > 0)
            throw new Exception("Inline f16 instructions differ from the exact oracle: " +
                string.Join("; ", errors));
    });
    static void DoubleToHalfKernel(
        Index1D idx, ArrayView<double> source, ArrayView<global::ILGPU.Half> target) =>
        target[idx] = (global::ILGPU.Half)source[idx];

    // cvt.rn.f16.f64 rounds twice on sm_50 hardware (through f32); the rewrite must not use it.
    [TestMethod]
    public async Task Tests_PTX_Float16_DoubleToHalf_RoundsOnce() =>
        await RunTest(async accelerator =>
    {
        double ulp11 = Math.Pow(2, -11);
        var values = new List<double>
        {
            1 + ulp11 + Math.Pow(2, -40),            // just above the tie: up
            1 + 2 * ulp11 + ulp11 - Math.Pow(2, -40), // just below the tie: down
            1 + ulp11,                                // exact tie: even (down)
            1 + 2 * ulp11 + ulp11,                    // exact tie: even (up)
            Math.Pow(2, -25) + Math.Pow(2, -60),      // above half the smallest subnormal
            Math.Pow(2, -25),                         // exact tie to zero
            Math.Pow(2, -25) - Math.Pow(2, -60),
            65520.0, 65519.99999999999, 65504.0, 1e-30, 1e30,
            0.0, -0.0, double.NaN, double.PositiveInfinity, double.NegativeInfinity,
        };
        int count = values.Count;
        for (int i = 0; i < count; i++)
            values.Add(-values[i]);
        var source = values.ToArray();
        using var sourceBuf = accelerator.Allocate1D(source);
        using var targetBuf = accelerator.Allocate1D<global::ILGPU.Half>(source.Length);
        var kernel = accelerator.LoadAutoGroupedStreamKernel<
            Index1D, ArrayView<double>, ArrayView<global::ILGPU.Half>>(DoubleToHalfKernel);
        kernel((Index1D)source.Length, sourceBuf.View, targetBuf.View);
        await accelerator.SynchronizeAsync();
        var target = await targetBuf.CopyToHostAsync<global::ILGPU.Half>();
        var errors = new List<string>();
        for (int i = 0; i < source.Length; i++)
        {
            ushort expected = ExactHalfOracle.FromDouble(source[i]);
            ushort actual = target[i].RawValue;
            bool ok = ExactHalfOracle.IsNaN(expected)
                ? ExactHalfOracle.IsNaN(actual)
                : actual == expected;
            if (!ok && errors.Count < 8)
                errors.Add($"({source[i]:R}): expected 0x{expected:X4}, got 0x{actual:X4}");
        }
        if (errors.Count > 0)
            throw new Exception("double -> Half is not a single rounding: " +
                string.Join("; ", errors));
    });

    // Any f16 instruction the rewrite does not know must be rejected at compile time with a
    // message naming it, never left for ptxas to fail with "requires .target sm_53".
    [TestMethod]
    public Task Tests_PTX_Float16_Emulation_RejectsUnemulatedInstructions()
    {
        var emulation = typeof(Context).Assembly.GetType(
            "ILGPU.Backends.PTX.PTXFloat16Emulation", throwOnError: true)!;
        var rewrite = emulation.GetMethod(
            "Rewrite",
            System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Static)!;
        string Rewrite(string ptx) =>
            (string)rewrite.Invoke(null, new object[] { ptx, CudaArchitecture.SM_50 })!;

        foreach (var op in new[]
        {
            "atom.global.add.noftz.f16\t%rs1, [%rd1], %rs2;",
            "tanh.approx.f16\t%rs1, %rs2;",
            "add.f16x2\t%r1, %r2, %r3;",
            "fma.rn.ftz.f16\t%rs1, %rs2, %rs3, %rs4;",
        })
        {
            try
            {
                Rewrite("\t" + op + "\n");
            }
            catch (System.Reflection.TargetInvocationException ex)
                when (ex.InnerException is CapabilityNotSupportedException inner)
            {
                string name = op.Split('\t')[0];
                if (!inner.Message.Contains(name) || !inner.Message.Contains("SM_50"))
                    throw new Exception($"Message does not name '{name}' and SM_50: {inner.Message}");
                continue;
            }
            throw new Exception($"'{op}' was not rejected by the f16 rewrite");
        }

        // What it does know must leave no native f16 arithmetic behind.
        string rewritten = Rewrite(
            "\tadd.ftz.f16\t%rs1, %rs2, %rs3;\n\tfma.rn.f16\t%rs1, %rs2, %rs3, 15360;\n" +
            "\t@%p1 setp.lt.f16\t%p2, %rs1, %rs2;\n\tex2.approx.f16\t%rs1, %rs2;\n");
        foreach (var line in rewritten.Split('\n'))
        {
            string t = System.Text.RegularExpressions.Regex.Replace(
                line.Trim(), @"^@!?%\w+\s+", string.Empty);
            bool nativeCvt = t.StartsWith("cvt.f32.f16") || t.StartsWith("cvt.f64.f16")
                || t.StartsWith("cvt.rn.f16.f32") || t.StartsWith("cvt.rn.f16.f64");
            if (t.Contains(".f16") && !nativeCvt)
                throw new Exception($"Native f16 instruction left after the rewrite: {t}");
        }
        return Task.CompletedTask;
    }

    // PTX vector memory intrinsics (Discussion #5 / PR #4 additions)
    // ld.v2.f32 vectorized load + st.v2.f32 vectorized store
    static void PTXVecF32x2CopyKernel(
        Index1D idx,
        ArrayView<float> src,
        ArrayView<float> dst)
    {
        int i = idx * 2;
        Float2 v = PTXMemory.LoadF32x2(ref src[i]);
        PTXMemory.StoreF32x2(ref dst[i], v);
    }

    [TestMethod]
    public async Task Tests_PTXVectorMemory_F32x2_LoadStore() =>
        await RunTest(async accelerator =>
    {
        const int N = 64; // must be multiple of 2
        var input = new float[N];
        for (int i = 0; i < N; i++) input[i] = i * 1.5f + 0.1f;
        using var srcBuf = accelerator.Allocate1D<float>(N);
        using var dstBuf = accelerator.Allocate1D<float>(N);
        srcBuf.CopyFromCPU(input);
        var kernel = accelerator.LoadAutoGroupedStreamKernel<
            Index1D, ArrayView<float>, ArrayView<float>>(PTXVecF32x2CopyKernel);
        kernel((Index1D)(N / 2), srcBuf.View, dstBuf.View);
        await accelerator.SynchronizeAsync();
        var output = await dstBuf.CopyToHostAsync<float>();
        for (int i = 0; i < N; i++)
            if (output[i] != input[i])
                throw new Exception($"PTXVecF32x2: index {i}: expected {input[i]}, got {output[i]}");
    });

    // ld.v4.f32 vectorized load + st.v4.f32 vectorized store
    static void PTXVecF32x4CopyKernel(
        Index1D idx,
        ArrayView<float> src,
        ArrayView<float> dst)
    {
        int i = idx * 4;
        Float4 v = PTXMemory.LoadF32x4(ref src[i]);
        PTXMemory.StoreF32x4(ref dst[i], v);
    }

    [TestMethod]
    public async Task Tests_PTXVectorMemory_F32x4_LoadStore() =>
        await RunTest(async accelerator =>
    {
        const int N = 64; // must be multiple of 4
        var input = new float[N];
        for (int i = 0; i < N; i++) input[i] = i * 2.0f - 5.5f;
        using var srcBuf = accelerator.Allocate1D<float>(N);
        using var dstBuf = accelerator.Allocate1D<float>(N);
        srcBuf.CopyFromCPU(input);
        var kernel = accelerator.LoadAutoGroupedStreamKernel<
            Index1D, ArrayView<float>, ArrayView<float>>(PTXVecF32x4CopyKernel);
        kernel((Index1D)(N / 4), srcBuf.View, dstBuf.View);
        await accelerator.SynchronizeAsync();
        var output = await dstBuf.CopyToHostAsync<float>();
        for (int i = 0; i < N; i++)
            if (output[i] != input[i])
                throw new Exception($"PTXVecF32x4: index {i}: expected {input[i]}, got {output[i]}");
    });

    // st.v2.f32 via scalar (x, y) form - each thread reads two scalars then stores vectorized
    static void PTXVecF32x2StoreScalarsKernel(
        Index1D idx,
        ArrayView<float> src,
        ArrayView<float> dst)
    {
        int i = idx * 2;
        PTXMemory.StoreF32x2(ref dst[i], src[i], src[i + 1]);
    }

    [TestMethod]
    public async Task Tests_PTXVectorMemory_F32x2_StoreScalars() =>
        await RunTest(async accelerator =>
    {
        const int N = 64;
        var input = new float[N];
        for (int i = 0; i < N; i++) input[i] = i * 0.75f;
        using var srcBuf = accelerator.Allocate1D<float>(N);
        using var dstBuf = accelerator.Allocate1D<float>(N);
        srcBuf.CopyFromCPU(input);
        var kernel = accelerator.LoadAutoGroupedStreamKernel<
            Index1D, ArrayView<float>, ArrayView<float>>(PTXVecF32x2StoreScalarsKernel);
        kernel((Index1D)(N / 2), srcBuf.View, dstBuf.View);
        await accelerator.SynchronizeAsync();
        var output = await dstBuf.CopyToHostAsync<float>();
        for (int i = 0; i < N; i++)
            if (output[i] != input[i])
                throw new Exception($"PTXVecF32x2Scalars: index {i}: expected {input[i]}, got {output[i]}");
    });

    // st.v4.f32 via scalar (x, y, z, w) form
    static void PTXVecF32x4StoreScalarsKernel(
        Index1D idx,
        ArrayView<float> src,
        ArrayView<float> dst)
    {
        int i = idx * 4;
        PTXMemory.StoreF32x4(ref dst[i], src[i], src[i + 1], src[i + 2], src[i + 3]);
    }

    [TestMethod]
    public async Task Tests_PTXVectorMemory_F32x4_StoreScalars() =>
        await RunTest(async accelerator =>
    {
        const int N = 64;
        var input = new float[N];
        for (int i = 0; i < N; i++) input[i] = i * 1.25f - 10.0f;
        using var srcBuf = accelerator.Allocate1D<float>(N);
        using var dstBuf = accelerator.Allocate1D<float>(N);
        srcBuf.CopyFromCPU(input);
        var kernel = accelerator.LoadAutoGroupedStreamKernel<
            Index1D, ArrayView<float>, ArrayView<float>>(PTXVecF32x4StoreScalarsKernel);
        kernel((Index1D)(N / 4), srcBuf.View, dstBuf.View);
        await accelerator.SynchronizeAsync();
        var output = await dstBuf.CopyToHostAsync<float>();
        for (int i = 0; i < N; i++)
            if (output[i] != input[i])
                throw new Exception($"PTXVecF32x4Scalars: index {i}: expected {input[i]}, got {output[i]}");
    });

    // ArrayView LoadVectorized / StoreVectorized using Float2 (vectorized copy via aligned cast)
    static void VectorizedFloat2CopyKernel(
        Index1D idx,
        ArrayView<float> src,
        ArrayView<float> dst)
    {
        // LoadVectorized loads a Float2 at element-index (idx*2) with 8-byte alignment
        var v = src.LoadVectorized<float, Float2>(idx * 2, 8);
        dst.StoreVectorized<float, Float2>(idx * 2, v, 8);
    }

    [TestMethod]
    public async Task Tests_ArrayView_LoadVectorized_Float2() =>
        await RunTest(async accelerator =>
    {
        const int N = 64;
        var input = new float[N];
        for (int i = 0; i < N; i++) input[i] = i * 3.0f + 1.0f;
        using var srcBuf = accelerator.Allocate1D<float>(N);
        using var dstBuf = accelerator.Allocate1D<float>(N);
        srcBuf.CopyFromCPU(input);
        var kernel = accelerator.LoadAutoGroupedStreamKernel<
            Index1D, ArrayView<float>, ArrayView<float>>(VectorizedFloat2CopyKernel);
        kernel((Index1D)(N / 2), srcBuf.View, dstBuf.View);
        await accelerator.SynchronizeAsync();
        var output = await dstBuf.CopyToHostAsync<float>();
        for (int i = 0; i < N; i++)
            if (output[i] != input[i])
                throw new Exception($"LoadVectorizedFloat2: index {i}: expected {input[i]}, got {output[i]}");
    });

    /// <summary>Test holder of idle device memory: gives buffers back newest-first when asked.</summary>
    sealed class IdleMemoryHolder : IDeviceMemoryReclaimer
    {
        public readonly List<MemoryBuffer1D<byte, Stride1D.Dense>> Idle = new();
        public long Reclaimed;
        public long LastUsedTimestamp { get; set; }
        public long ReclaimableBytes { get { long n = 0; foreach (var b in Idle) n += b.LengthInBytes; return n; } }
        public long Reclaim(long bytesWanted)
        {
            long freed = 0;
            while (freed < bytesWanted && Idle.Count > 0)
            {
                var b = Idle[^1];
                Idle.RemoveAt(Idle.Count - 1);
                freed += b.LengthInBytes;
                b.Dispose();
            }
            Reclaimed += freed;
            return freed;
        }
        public void DisposeAll() { foreach (var b in Idle) b.Dispose(); Idle.Clear(); }
    }

    /// <summary>
    /// An allocation that would cut into the headroom makes a registered holder give back idle memory BEFORE the
    /// allocation, so the device never runs out. A driver with CUDA sysmem fallback (Windows' default) never fails
    /// the allocation - it spills it into system RAM - so reclaiming only after a failure never ran there
    /// (Vertex 2026-10-12: 7.3 GB idle in buffer pools, 1.4 GB spilled, replies took minutes). Red-check: without
    /// the pre-allocation check the three new chunks spill and free memory ends below the headroom.
    /// </summary>
    [TestMethod]
    public async Task Tests_MemoryPressure_ReclaimsIdleMemoryBeforeAllocating() =>
        await RunTest(async accelerator =>
    {
        if (!accelerator.TryGetFreeMemory(out long free))
            throw new UnsupportedTestException("backend cannot report free device memory");
        const long Chunk = 256L * 1024 * 1024;
        const long Headroom = 512L * 1024 * 1024;
        accelerator.DeviceMemoryHeadroomBytes = Headroom;
        var holder = new IdleMemoryHolder();
        var fresh = new List<MemoryBuffer1D<byte, Stride1D.Dense>>();
        try
        {
            // Fill the device with idle memory until only headroom + 2 chunks are free (nothing registered yet,
            // so this filling does not reclaim anything).
            while (free > Headroom + 2 * Chunk)
            {
                holder.Idle.Add(accelerator.Allocate1D<byte>(Chunk));
                accelerator.TryGetFreeMemory(out free);
            }
            if (holder.Idle.Count < 4)
                throw new UnsupportedTestException($"too little free device memory to test ({free / 1048576} MiB)");
            accelerator.RegisterReclaimer(holder);

            // Three more chunks do not fit above the headroom: the holder must make room first.
            for (int i = 0; i < 3; i++)
                fresh.Add(accelerator.Allocate1D<byte>(Chunk));
            foreach (var b in fresh)
                b.MemSetToZero();
            await accelerator.SynchronizeAsync();
            accelerator.TryGetFreeMemory(out long after);

            if (holder.Reclaimed < Chunk)
                throw new Exception($"holder gave back {holder.Reclaimed / 1048576} MiB; expected at least one {Chunk / 1048576} MiB chunk");
            // Allow half a chunk of slack for the driver's own bookkeeping; a spill leaves far less than this.
            if (after < Headroom - Chunk / 2)
                throw new Exception($"free device memory fell to {after / 1048576} MiB, below the {Headroom / 1048576} MiB headroom: the allocations spilled");
        }
        finally
        {
            accelerator.UnregisterReclaimer(holder);
            accelerator.DeviceMemoryHeadroomBytes = null;
            foreach (var b in fresh) b.Dispose();
            holder.DisposeAll();
        }
    });

    /// <summary>The least recently used holder gives memory back first; the active one keeps its buffers.</summary>
    [TestMethod]
    public async Task Tests_MemoryPressure_LeastRecentlyUsedHolderGivesBackFirst() =>
        await RunTest(async accelerator =>
    {
        const long Chunk = 16L * 1024 * 1024;
        var idle = new IdleMemoryHolder { LastUsedTimestamp = 100 };
        var active = new IdleMemoryHolder { LastUsedTimestamp = 200 };
        try
        {
            for (int i = 0; i < 2; i++)
            {
                idle.Idle.Add(accelerator.Allocate1D<byte>(Chunk));
                active.Idle.Add(accelerator.Allocate1D<byte>(Chunk));
            }
            // Registered active-first so list order cannot pass for LRU order.
            accelerator.RegisterReclaimer(active);
            accelerator.RegisterReclaimer(idle);
            long freed = accelerator.ReclaimDeviceMemory(Chunk + Chunk / 2);
            if (freed != 2 * Chunk || idle.Reclaimed != 2 * Chunk || active.Reclaimed != 0)
                throw new Exception($"freed {freed}, least recent gave {idle.Reclaimed}, most recent gave {active.Reclaimed}; " +
                                    $"expected the least recent to give both its chunks and the most recent none");
            freed = accelerator.ReclaimDeviceMemory(Chunk);
            if (freed != Chunk || active.Reclaimed != Chunk)
                throw new Exception($"second reclaim freed {freed}; the most recent holder should give one chunk once the other is empty");
        }
        finally
        {
            accelerator.UnregisterReclaimer(idle);
            accelerator.UnregisterReclaimer(active);
            idle.DisposeAll();
            active.DisposeAll();
        }
        await Task.CompletedTask;
    });

    /// <summary>Runs <paramref name="action"/> on a NEW thread (no CUDA context was ever made current on it) and rethrows its exception.</summary>
    static void OnFreshThread(Action action)
    {
        Exception? error = null;
        var thread = new Thread(() => { try { action(); } catch (Exception e) { error = e; } });
        thread.Start();
        thread.Join();
        if (error != null) throw new Exception("on a fresh thread: " + error.Message, error);
    }

    static void AddHostValue(Index1D i, ArrayView<long> to, ArrayView<long> hostFrom, long add) => to[i] = hostFrom[i] * 3 + add;

    // The view of a page-locked array has the memory's address for the device, so a kernel can read and write host memory itself, without a copy.
    // SpawnDev.ILGPU.ML wants to read experts of a model that way (2026-12-29); nothing had tested it.
    [TestMethod]
    public async Task Tests_PageLocked_KernelReadsAndWritesHostMemory() =>
        await RunTest(async accelerator =>
    {
        if (!((CudaAccelerator)accelerator).Device.SupportsMappingHostMemory)
            throw new UnsupportedTestException("this device cannot map host memory");
        const int Length = 1 << 20, Offset = 12_345, Part = 300_001;
        using var from = accelerator.AllocatePageLocked1D<long>(Length);
        using var to = accelerator.AllocatePageLocked1D<long>(Length);
        using var device = accelerator.Allocate1D<long>(Length);
        var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<long>, long>(AddHostValue);
        for (int round = 0; round < 3; round++)
        {
            // Other values every round: what the kernel reads is the memory of now, not an earlier copy
            var span = from.Span;
            for (int i = 0; i < Length; i++) span[i] = i * 0x1E3779B97F4A7C15L + round;
            to.Span.Fill(-1);
            device.MemSetToZero();
            kernel(Length, device.View.AsContiguous(), from.ArrayView, round);
            kernel(Part, to.ArrayView.SubView(Offset, Part), from.ArrayView.SubView(Offset, Part), 7);
            accelerator.Synchronize();
            var got = device.GetAsArray1D();
            for (int i = 0; i < Length; i++)
            {
                long value = i * 0x1E3779B97F4A7C15L + round;
                if (got[i] != value * 3 + round) throw new Exception($"round {round}, read: element {i} is {got[i]}, expected {value * 3 + round}");
                long wrote = i >= Offset && i < Offset + Part ? value * 3 + 7 : -1;
                if (to.Span[i] != wrote) throw new Exception($"round {round}, written: element {i} is {to.Span[i]}, expected {wrote}");
            }
        }
        await Task.CompletedTask;
    });

    static void WrongAssemblyKernel(Index1D i, ArrayView<int> to)
    {
        CudaAsm.Emit("no_such_instruction.u32 %0, %1;", out uint result, (uint)i.X);
        to[i] = (int)result;
    }

    static void IndexTimesThreeKernel(Index1D i, ArrayView<int> to) => to[i] = i * 3;

    // A kernel that CUDA refuses was already registered with its accelerator, and clearing up released a module that was never loaded: "invalid resource handle" from the
    // accelerator's Dispose took the place of the assembler's message (Lore and Tuvok, 2026-12-29).
    [TestMethod]
    public async Task Tests_KernelThatFailsToLoad_KeepsItsErrorAndTheAccelerator() =>
        await RunTest(async accelerator =>
    {
        Exception? seen = null;
        try
        {
            using var own = ((CudaAccelerator)accelerator).Device.CreateAccelerator(accelerator.Context);
            using var to = own.Allocate1D<int>(64);
            Exception? first = null;
            try { own.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(WrongAssemblyKernel)(64, to.View.AsContiguous()); }
            catch (Exception ex) { first = ex; }
            if (first == null) throw new Exception("the wrong instruction was accepted");
            // The accelerator goes on working
            own.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(IndexTimesThreeKernel)(64, to.View.AsContiguous());
            own.Synchronize();
            var got = to.GetAsArray1D();
            for (int i = 0; i < got.Length; i++)
                if (got[i] != i * 3) throw new Exception($"the kernel after it: element {i} is {got[i]}, expected {i * 3}");
            throw first;        // as a program without a catch of its own would leave the using
        }
        catch (Exception ex) { seen = ex; }
        for (var ex = seen; ex != null; ex = ex.InnerException)
            if (ex.Message.Contains("no_such_instruction")) return;
        throw new Exception($"the assembler's message is gone: {seen}");
    });

    // AllocatePageLocked1D registers the pinned array with cuMemHostRegister, which acts on the CALLING thread's current
    // context. Accelerator.CreatePageLockFromPinned did not bind the accelerator first (AllocateRaw, CreateStream, LoadKernel
    // and every dispose do), so a page-locked array allocated off the thread that created the accelerator threw "invalid
    // device context" (Tuvok 2026-11-18: ML StreamedModelWeights block images rented on Task.Run threads). A thread-pool
    // thread may already have the context current from an earlier call, which made it look intermittent, so this test uses
    // brand-new threads for the allocation AND the dispose, and moves 64 MB (a streamed weight block) through the array.
    [TestMethod]
    public async Task Tests_PageLocked_AllocateAndDisposeOnAnotherThread() =>
        await RunTest(async accelerator =>
    {
        var cuda = (CudaAccelerator)accelerator;
        if (!cuda.Device.SupportsMappingHostMemory)
            throw new UnsupportedTestException("this device cannot page-lock host memory (no cuMemHostRegister path to test)");
        const int Length = 64 * 1024 * 1024;
        PageLockedArray1D<byte>? pageLocked = null;
        OnFreshThread(() =>
        {
            pageLocked = accelerator.AllocatePageLocked1D<byte>(Length, true);
            var span = pageLocked.Span;
            for (int i = 0; i < span.Length; i++) span[i] = (byte)(i * 7 + (i >> 13));
        });
        using var device = accelerator.Allocate1D<byte>(Length);
        device.View.CopyFrom(pageLocked!.ArrayView);
        device.MemSetToZero();
        device.View.CopyFrom(pageLocked.ArrayView); // the zero fill proves the second copy, not a stale first one, is read back
        accelerator.Synchronize();
        var back = device.GetAsArray1D();
        for (int i = 0; i < Length; i++)
        {
            if (back[i] != (byte)(i * 7 + (i >> 13)))
                throw new Exception($"byte {i}: {back[i]} after the round trip, expected {(byte)(i * 7 + (i >> 13))}");
        }
        OnFreshThread(() => pageLocked.Dispose());
        await Task.CompletedTask;
    });
}
