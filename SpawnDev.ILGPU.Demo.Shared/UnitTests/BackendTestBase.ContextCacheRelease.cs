using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Part: releasing the context's compiler caches while the context lives.
    //
    // A Context keeps the IR and type information of every method it has compiled, for its whole life. In a browser page the
    // context lives as long as the page, so that grows with every kernel loaded: SpawnDev.Codecs' lossy WebP encoder (about 20
    // kernels) leaves +20.1 MiB on Wasm / +28.4 MiB on WebGPU, of which Context.ClearCache(ClearCacheMode.Default) frees 16.1 /
    // 19.6 MiB (ClearCacheMode.Everything frees nothing more; the launcher assembly nothing). Measured 2026-11-20.
    // This test checks the two things releasing it must not break, on every lane: kernels loaded before the release keep
    // running, and kernels loaded after it compile (re-importing what they share with the earlier ones), through the public
    // accelerator.ReleaseCompilerCaches() (5.4.44). It reports the load
    // time of a kernel after a release against one with the cache warm: that re-import is what a release costs.
    public abstract partial class BackendTestBase
    {
        // a helper big enough that importing it again costs something measurable, shared by the three kernels below
        static int CacheRelease_Mix(int x, int salt)
        {
            int h = x * 73856093 ^ salt * 19349663;
            for (int r = 0; r < 4; r++)
            {
                h ^= h << 13; h ^= (int)((uint)h >> 17); h ^= h << 5;
                h += (r * 83492791) ^ (x >> r);
                h = (h & 1) != 0 ? h * 3 + salt : (h >> 1) ^ (salt << 2);
            }
            return h;
        }

        static void CacheRelease_KernelA(Index1D i, ArrayView<int> o) { o[i] = CacheRelease_Mix(i, 1); }
        static void CacheRelease_KernelB(Index1D i, ArrayView<int> o) { o[i] = CacheRelease_Mix(i, 2) + 7; }
        static void CacheRelease_KernelC(Index1D i, ArrayView<int> o) { o[i] = CacheRelease_Mix(i, 3) ^ 0x5A5A; }

        [TestMethod(Timeout = 180000)]
        public async Task Context_ClearCacheDefault_LoadedKernelsKeepRunning_NewOnesCompile() => await RunTest(async accelerator =>
        {
            const int n = 4096;
            using var buf = accelerator.Allocate1D<int>(n);
            async Task Check(string what, Action<Index1D, ArrayView<int>> kernel, Func<int, int> expected)
            {
                kernel(n, buf.View);
                await accelerator.SynchronizeAsync();
                var got = await buf.CopyToHostAsync();
                for (int i = 0; i < n; i++)
                    if (got[i] != expected(i))
                        throw new Exception($"{accelerator.AcceleratorType}: {what}: element {i} is {got[i]}, expected {expected(i)}");
            }

            var a = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_KernelA);
            await Check("A", a, i => CacheRelease_Mix(i, 1));

            // a sibling with the cache warm (it shares CacheRelease_Mix with A)
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var b = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_KernelB);
            double warmMs = sw.Elapsed.TotalMilliseconds;
            await Check("B (cache warm)", b, i => CacheRelease_Mix(i, 2) + 7);

            accelerator.ReleaseCompilerCaches();   // = accelerator.Context.ClearCache(ClearCacheMode.Default)

            // kernels loaded before the release keep running
            await Check("A after ClearCache(Default)", a, i => CacheRelease_Mix(i, 1));
            await Check("B after ClearCache(Default)", b, i => CacheRelease_Mix(i, 2) + 7);

            // a kernel loaded after it compiles (re-importing the shared helper)
            sw.Restart();
            var c = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_KernelC);
            double afterMs = sw.Elapsed.TotalMilliseconds;
            await Check("C (loaded after ClearCache(Default))", c, i => CacheRelease_Mix(i, 3) ^ 0x5A5A);

            Console.WriteLine($"[report] {accelerator.AcceleratorType} ContextCacheRelease: sibling kernel load {warmMs:F1} ms with the cache warm, {afterMs:F1} ms after ClearCache(Default)");
        });

        // A SpecializedValue kernel keeps the IR its load built and compiles each NEW value from it at launch
        // (SpecializationCache.SpecializeKernel). That IR was built before the release; a value first launched after it must
        // still compile and run its own path. Reuses SpecializedBranchKernel / SpecializedBranchHost.
        [TestMethod(Timeout = 180000)]
        public async Task Context_ClearCacheDefault_SpecializedKernelCompilesNewValuesAfter() => await RunTest(async accelerator =>
        {
            const int n = 1024;
            var input = new int[n];
            for (int i = 0; i < n; i++) input[i] = i * 37 - 5000;
            using var x = accelerator.Allocate1D(input);
            using var y = accelerator.Allocate1D<int>(n);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, SpecializedValue<int>, ArrayView<int>, ArrayView<int>>(SpecializedBranchKernel);
            async Task Check(string when, int op)
            {
                kernel(n, new SpecializedValue<int>(op), x.View, y.View);
                var got = await y.CopyToHostAsync<int>();
                for (int i = 0; i < n; i++)
                    if (got[i] != SpecializedBranchHost(op, input[i]))
                        throw new Exception($"{accelerator.AcceleratorType}: op {op} {when}: x = {input[i]}: got {got[i]}, want {SpecializedBranchHost(op, input[i])}");
            }
            await Check("before the release", 0);
            accelerator.ReleaseCompilerCaches();
            await Check("first launched after the release", 2);
            await Check("compiled before the release", 0);
            accelerator.ReleaseCompilerCaches();
            await Check("first launched after a second release", 1);
        });

        // Operations of this test alone, so that no other test has already compiled the group functions for them.
        public readonly struct CacheReleaseSumInt32 : IScanReduceOperation<int>
        {
            public string CLCommand => "add";
            public int Identity => 0;
            public int Apply(int first, int second) => first + second;
            public void AtomicApply(ref int target, int value) => throw new NotSupportedException();
        }
        public readonly struct CacheReleaseSumInt64 : IScanReduceOperation<long>
        {
            public string CLCommand => "add";
            public long Identity => 0;
            public long Apply(long first, long second) => first + second;
            public void AtomicApply(ref long target, long value) => throw new NotSupportedException();
        }
        public readonly struct CacheReleaseSumDouble : IScanReduceOperation<double>
        {
            public string CLCommand => "add";
            public double Identity => 0;
            public double Apply(double first, double second) => first + second;
            public void AtomicApply(ref double target, double value) => throw new NotSupportedException();
        }

        static int CacheRelease_Thread() => Grid.IdxX * Group.DimX + Group.IdxX;
        static void CacheRelease_InclusiveKernel<T, TOp>(ArrayView<T> x, ArrayView<T> y) where T : unmanaged where TOp : struct, IScanReduceOperation<T>
        { int g = CacheRelease_Thread(); y[g] = GroupExtensions.InclusiveScan<T, TOp>(x[g]); }
        static void CacheRelease_ExclusiveKernel<T, TOp>(ArrayView<T> x, ArrayView<T> y) where T : unmanaged where TOp : struct, IScanReduceOperation<T>
        { int g = CacheRelease_Thread(); y[g] = GroupExtensions.ExclusiveScan<T, TOp>(x[g]); }
        static void CacheRelease_TotalKernel<T, TOp>(ArrayView<T> x, ArrayView<T> y) where T : unmanaged where TOp : struct, IScanReduceOperation<T>
        { int g = CacheRelease_Thread(); GroupExtensions.ExclusiveScanWithTotal<T, TOp>(x[g], out var total); y[g] = total; }
        static void CacheRelease_AllReduceKernel<T, TOp>(ArrayView<T> x, ArrayView<T> y) where T : unmanaged where TOp : struct, IScanReduceOperation<T>
        { int g = CacheRelease_Thread(); y[g] = GroupExtensions.AllReduce<T, TOp>(x[g]); }
        static void CacheRelease_ReduceKernel<T, TOp>(ArrayView<T> x, ArrayView<T> y) where T : unmanaged where TOp : struct, IScanReduceOperation<T>
        { int g = CacheRelease_Thread(); y[g] = GroupExtensions.Reduce<T, TOp>(x[g]); }

        // A backend compiles the group and warp functions in a context of their own, and they share helpers: both scans of a
        // group are made of the same inclusive one. A release left that context as it was, so the scan loaded after it called a
        // helper that still had the types from before, and the kernel did not compile (found 2026-12-25 on WebGPU, there since 5.4.44).
        [TestMethod(Timeout = 180000)]
        public async Task Context_ClearCacheDefault_GroupAndWarpFunctionsCompileAfter() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no communication between threads");
            const int groups = 3, size = 32;
            var wrong = new List<string>();
            async Task Case<T, TOp>(Func<int, T> value) where T : unmanaged where TOp : struct, IScanReduceOperation<T>
            {
                TOp op = default;
                var data = new T[groups * size];
                for (int i = 0; i < data.Length; i++) data[i] = value(i);
                T Fold(int group, int count) { T r = op.Identity; for (int i = 0; i < count; i++) r = op.Apply(r, data[group * size + i]); return r; }
                using var input = accelerator.Allocate1D(data);
                using var output = accelerator.Allocate1D<T>(data.Length);
                (string Name, Action<ArrayView<T>, ArrayView<T>> Kernel, Func<int, int> Count)[] kernels =
                {
                    ("InclusiveScan", CacheRelease_InclusiveKernel<T, TOp>, t => t + 1),
                    ("ExclusiveScan", CacheRelease_ExclusiveKernel<T, TOp>, t => t),
                    ("ExclusiveScanWithTotal", CacheRelease_TotalKernel<T, TOp>, t => size),
                    ("AllReduce", CacheRelease_AllReduceKernel<T, TOp>, t => size),
                    ("Reduce", CacheRelease_ReduceKernel<T, TOp>, t => t == 0 ? size : -1),   // only the first thread's is defined
                };
                foreach (var (name, kernel, count) in kernels)
                {
                    try
                    {
                        output.MemSetToZero();
                        accelerator.LoadStreamKernel(kernel)(new KernelConfig(groups, size), input.View, output.View);
                        await accelerator.SynchronizeAsync();
                        var got = await output.CopyToHostAsync<T>();
                        for (int i = 0; i < got.Length; i++)
                        {
                            if (count(i % size) is not (>= 0 and var c) || got[i].Equals(Fold(i / size, c))) continue;
                            wrong.Add($"{name}<{typeof(T).Name}>: element {i} is {got[i]}, expected {Fold(i / size, c)}");
                            break;
                        }
                    }
                    catch (Exception e) { wrong.Add($"{name}<{typeof(T).Name}>: {e.GetType().Name}: {e.Message.Split('\n')[0]} <- {e.InnerException?.GetType().Name}: {e.InnerException?.Message.Split('\n')[0]}"); }
                    accelerator.ReleaseCompilerCaches();
                }
            }
            await Case<int, CacheReleaseSumInt32>(i => i * 7919 % 1009 - 500);
            await Case<long, CacheReleaseSumInt64>(i => (i * 7919 % 1009 - 500) * 0x1_2345_6789L);
            await Case<double, CacheReleaseSumDouble>(i => (i * 7919 % 1009 - 500) * 65537.0 + 0.5);

            if (accelerator.AcceleratorType != AcceleratorType.OpenCL || accelerator.SupportsWarpShuffle())
            {
                var ran = new List<string>();
                foreach (var op in new[] { WgOp.WarpScan, WgOp.WarpReduce, WgOp.WarpBroadcast, WgOp.Shuffle })
                {
                    await WgCase<int, CacheReleaseSumInt32>(accelerator, op, i => i * 7919 % 1009 - 500, wrong, ran);
                    accelerator.ReleaseCompilerCaches();
                    await WgCase<long, CacheReleaseSumInt64>(accelerator, op, i => (i * 7919 % 1009 - 500) * 0x1_2345_6789L, wrong, ran);
                    accelerator.ReleaseCompilerCaches();
                }
                if (ran.Count == 0) wrong.Add("no warp operation ran");
            }
            if (wrong.Count > 0) throw new Exception($"{accelerator.AcceleratorType}: {wrong.Count} wrong:\n" + string.Join("\n", wrong));
        });

        public struct CacheReleasePair { public int A; public long B; }
        public readonly struct CacheReleaseSumPair : IScanReduceOperation<CacheReleasePair>
        {
            public string CLCommand => "";
            public CacheReleasePair Identity => default;
            public CacheReleasePair Apply(CacheReleasePair first, CacheReleasePair second) => new() { A = first.A + second.A, B = first.B + second.B };
            public void AtomicApply(ref CacheReleasePair target, CacheReleasePair value) => throw new NotSupportedException();
        }

        static void CacheRelease_SpecializedGroupKernel(ArrayView<int> x, ArrayView<int> y, SpecializedValue<int> op)
        {
            int g = CacheRelease_Thread(), v = x[g];
            if (op.Value == 0) y[g] = GroupExtensions.InclusiveScan<int, CacheReleaseSumInt32>(v);
            else if (op.Value == 1) { int scan = GroupExtensions.ExclusiveScanWithBoundaries<int, CacheReleaseSumInt32>(v, out var b); y[g] = scan * 3 + b.LeftBoundary; }
            else if (op.Value == 2) { int scan = GroupExtensions.ExclusiveScanWithTotal<int, CacheReleaseSumInt32>(v, out var total); y[g] = scan * 3 + total; }
            else { var sum = GroupExtensions.AllReduce<CacheReleasePair, CacheReleaseSumPair>(new CacheReleasePair { A = v, B = v * 5L }); y[g] = sum.A + (int)sum.B; }
        }

        // The other way round: the kernel's own code is from before the release, the group functions of a new value from after it.
        [TestMethod(Timeout = 180000)]
        public async Task Context_ClearCacheDefault_SpecializedKernelWithGroupFunctions() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no communication between threads");
            const int groups = 3, size = 32;
            var data = new int[groups * size];
            for (int i = 0; i < data.Length; i++) data[i] = i * 7919 % 1009 - 500;
            int Sum(int group, int count) { int s = 0; for (int i = 0; i < count; i++) s += data[group * size + i]; return s; }
            int Want(int op, int i) => op switch
            {
                0 => Sum(i / size, i % size + 1),
                1 => Sum(i / size, i % size) * 3 + data[i / size * size],
                2 => Sum(i / size, i % size) * 3 + Sum(i / size, size),
                _ => Sum(i / size, size) * 6,
            };
            using var x = accelerator.Allocate1D(data);
            using var y = accelerator.Allocate1D<int>(data.Length);
            var wrong = new List<string>();
            var kernel = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>, SpecializedValue<int>>(CacheRelease_SpecializedGroupKernel);
            foreach (int op in new[] { 0, 1, 2, 3, 0 })   // the last launch finds the kernel of the first
            {
                if (op == 3 && accelerator.AcceleratorType == AcceleratorType.OpenCL) continue;   // OpenCL reduces with its own operations only
                try
                {
                    kernel(new KernelConfig(groups, size), x.View, y.View, new SpecializedValue<int>(op));
                    await accelerator.SynchronizeAsync();
                    var got = await y.CopyToHostAsync<int>();
                    for (int i = 0; i < got.Length; i++)
                    {
                        if (got[i] == Want(op, i)) continue;
                        wrong.Add($"value {op}: element {i} is {got[i]}, expected {Want(op, i)}");
                        break;
                    }
                }
                catch (Exception e) { wrong.Add($"value {op}: {e.GetType().Name}: {e.Message.Split('\n')[0]} <- {e.InnerException?.GetType().Name}: {e.InnerException?.Message.Split('\n')[0]}"); }
                accelerator.ReleaseCompilerCaches();
            }
            if (wrong.Count > 0) throw new Exception($"{accelerator.AcceleratorType}: {wrong.Count} wrong:\n" + string.Join("\n", wrong));
        });

        // Distinct kernel METHODS (one per salt type), so every load below really compiles: a reload of one method is served
        // from the accelerator's kernel cache without touching the compiler.
        public interface ICacheReleaseSalt { int Salt { get; } }
        public struct CacheReleaseSalt00 : ICacheReleaseSalt { public int Salt => 100; }
        public struct CacheReleaseSalt01 : ICacheReleaseSalt { public int Salt => 101; }
        public struct CacheReleaseSalt02 : ICacheReleaseSalt { public int Salt => 102; }
        public struct CacheReleaseSalt03 : ICacheReleaseSalt { public int Salt => 103; }
        public struct CacheReleaseSalt04 : ICacheReleaseSalt { public int Salt => 104; }
        public struct CacheReleaseSalt05 : ICacheReleaseSalt { public int Salt => 105; }
        public struct CacheReleaseSalt06 : ICacheReleaseSalt { public int Salt => 106; }
        public struct CacheReleaseSalt07 : ICacheReleaseSalt { public int Salt => 107; }
        public struct CacheReleaseSalt08 : ICacheReleaseSalt { public int Salt => 108; }
        public struct CacheReleaseSalt09 : ICacheReleaseSalt { public int Salt => 109; }
        public struct CacheReleaseSalt10 : ICacheReleaseSalt { public int Salt => 110; }
        public struct CacheReleaseSalt11 : ICacheReleaseSalt { public int Salt => 111; }
        public struct CacheReleaseSalt12 : ICacheReleaseSalt { public int Salt => 112; }
        public struct CacheReleaseSalt13 : ICacheReleaseSalt { public int Salt => 113; }
        public struct CacheReleaseSalt14 : ICacheReleaseSalt { public int Salt => 114; }
        public struct CacheReleaseSalt15 : ICacheReleaseSalt { public int Salt => 115; }

        static void CacheRelease_SaltKernel<TSalt>(Index1D i, ArrayView<int> o) where TSalt : struct, ICacheReleaseSalt =>
            o[i] = CacheRelease_Mix(i, default(TSalt).Salt) - default(TSalt).Salt;

        // ReleaseCompilerCaches from one thread while another thread loads kernels on the same accelerator (SpawnDev.Codecs:
        // one codec's warm-up releases at the end of its loads while another codec's warm-up is still compiling). Before
        // 5.4.44's compile lock nothing excluded the two: codeGenerationSemaphore covers only the frontend phase, and the
        // release emptied the IR methods, the type unification and the CPU argument mapper under a live compile (Geordi,
        // 2026-11-22, from source). Every kernel loaded during the release storm must compile and compute the right values.
        // Browsers run .NET on one thread: there is no second thread to race, so the browser lanes do not apply.
        [TestMethod(Timeout = 300000)]
        public async Task Context_ClearCacheDefault_WhileAnotherThreadLoadsKernels_EveryKernelCorrect() => await RunTest(async accelerator =>
        {
            if (OperatingSystem.IsBrowser())
                throw new UnsupportedTestException("browser .NET runs on one thread: a release cannot overlap a load");
            var loaders = new Func<Action<Index1D, ArrayView<int>>>[]
            {
                () => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_SaltKernel<CacheReleaseSalt00>),
                () => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_SaltKernel<CacheReleaseSalt01>),
                () => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_SaltKernel<CacheReleaseSalt02>),
                () => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_SaltKernel<CacheReleaseSalt03>),
                () => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_SaltKernel<CacheReleaseSalt04>),
                () => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_SaltKernel<CacheReleaseSalt05>),
                () => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_SaltKernel<CacheReleaseSalt06>),
                () => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_SaltKernel<CacheReleaseSalt07>),
                () => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_SaltKernel<CacheReleaseSalt08>),
                () => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_SaltKernel<CacheReleaseSalt09>),
                () => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_SaltKernel<CacheReleaseSalt10>),
                () => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_SaltKernel<CacheReleaseSalt11>),
                () => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_SaltKernel<CacheReleaseSalt12>),
                () => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_SaltKernel<CacheReleaseSalt13>),
                () => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_SaltKernel<CacheReleaseSalt14>),
                () => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_SaltKernel<CacheReleaseSalt15>),
            };
            var kernels = new Action<Index1D, ArrayView<int>>[loaders.Length];
            int releases = 0;
            using var loadsDone = new System.Threading.ManualResetEventSlim(false);
            // the releaser runs until every load has returned, so each compile overlaps releases. Thread.Yield between them
            // lets a waiting load in (the lock prefers a waiting writer); Thread.Sleep(1) was too coarse (~15 ms on Windows):
            // the CPU / Velocity compiles (~3 ms) finished 16 loads within 6 releases
            var releaser = Task.Factory.StartNew(() =>
            {
                while (!loadsDone.IsSet) { accelerator.ReleaseCompilerCaches(); releases++; System.Threading.Thread.Yield(); }
            }, TaskCreationOptions.LongRunning);
            var loader = Task.Factory.StartNew(() =>
            {
                try { for (int k = 0; k < loaders.Length; k++) kernels[k] = loaders[k](); }
                finally { loadsDone.Set(); }
            }, TaskCreationOptions.LongRunning);
            Exception? loadError = null, releaseError = null;
            try { await loader; } catch (Exception e) { loadError = e; }
            try { await releaser; } catch (Exception e) { releaseError = e; }
            if (loadError != null) throw new Exception($"{accelerator.AcceleratorType}: a kernel load failed while another thread released the compiler caches ({releases} releases): {loadError}");
            if (releaseError != null) throw new Exception($"{accelerator.AcceleratorType}: ReleaseCompilerCaches failed while another thread loaded kernels: {releaseError}");
            if (releases < loaders.Length)
                throw new Exception($"{accelerator.AcceleratorType}: only {releases} releases ran during {loaders.Length} loads; the test did not overlap them");

            const int n = 4096;
            using var buf = accelerator.Allocate1D<int>(n);
            for (int k = 0; k < kernels.Length; k++)
            {
                int salt = 100 + k;
                kernels[k](n, buf.View);
                await accelerator.SynchronizeAsync();
                var got = await buf.CopyToHostAsync();
                for (int i = 0; i < n; i++)
                    if (got[i] != CacheRelease_Mix(i, salt) - salt)
                        throw new Exception($"{accelerator.AcceleratorType}: kernel {k} (loaded during the releases): element {i} is {got[i]}, expected {CacheRelease_Mix(i, salt) - salt}");
            }
            Console.WriteLine($"[report] {accelerator.AcceleratorType} ReleaseCompilerCaches concurrent: {loaders.Length} loads overlapped {releases} releases, all correct");
        });

        // KERNEL LIFETIME + the shader-artifact cache (5.4.45). ILGPU's kernel cache is weak by design: a kernel lives as long
        // as its owner holds its launcher, and the next GC after that frees it (unless it is loaded again before: Accelerator.MaxNumberOfKeptKernels). A kernel loaded again after that is rebuilt; on
        // the browser backends, where generating it costs the most, the process-wide shader-artifact cache rebuilds it from the
        // generated code it kept (no IR, no code generation), also after ReleaseCompilerCaches dropped the context's IR.
        // Measured 2026-11-22 before this: WebGPU's shader-resolve cache held every dispatched compiled kernel strongly
        // (a dropped kernel was never collected there, unlike every other backend), and Wasm / WebGL had no artifact cache
        // (a Codecs VP9 decoder re-created after a GC recompiled 3 kernels in 1.9 s on Wasm with the release on).
        public struct CacheReleaseSalt20 : ICacheReleaseSalt { public int Salt => 120; }
        public struct CacheReleaseSalt21 : ICacheReleaseSalt { public int Salt => 121; }

        // Loads and runs a kernel and checks its output; the launcher is a local of this frame, so the caller holds only the
        // returned weak reference to it.
        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
        static async Task<WeakReference> CacheRelease_LoadRunAndDrop(Accelerator accelerator, Func<Action<Index1D, ArrayView<int>>> load, int salt)
        {
            const int n = 256;
            using var buf = accelerator.Allocate1D<int>(n);
            var k = load();
            k(n, buf.View);
            await accelerator.SynchronizeAsync();
            var got = await buf.CopyToHostAsync();
            for (int i = 0; i < n; i++)
                if (got[i] != CacheRelease_Mix(i, salt) - salt)
                    throw new Exception($"{accelerator.AcceleratorType}: salt {salt}: element {i} is {got[i]}, expected {CacheRelease_Mix(i, salt) - salt}");
            return new WeakReference(k);
        }

        // Collects until the launcher is gone. Browser .NET scans the stack conservatively, so each round first returns to the
        // event loop (Task.Delay), as a test boundary does; otherwise a stale stack slot can keep the launcher alive.
        static async Task CacheRelease_CollectUntilDead(Accelerator accelerator, WeakReference launcher)
        {
            for (int r = 0; r < 20 && launcher.IsAlive; r++) { await Task.Delay(20); GC.Collect(); GC.WaitForPendingFinalizers(); GC.Collect(); }
            if (launcher.IsAlive)
                throw new Exception($"{accelerator.AcceleratorType}: the dropped kernel's launcher survived 20 full GCs; the test cannot measure its reload");
        }

        public struct CacheReleaseSalt22 : ICacheReleaseSalt { public int Salt => 122; }
        public struct CacheReleaseSalt23 : ICacheReleaseSalt { public int Salt => 123; }

        // Code that loads a kernel on every call and forgets it: LeakyReLU, Sub and 150 more places in SpawnDev.ILGPU.ML (2026-12-24). It was compiled anew after every GC.
        [TestMethod(Timeout = 180000)]
        public async Task KernelLifetime_AKernelLoadedAgainIsKept() => await RunTest(async accelerator =>
        {
            Func<Action<Index1D, ArrayView<int>>> load = () => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_SaltKernel<CacheReleaseSalt22>);
            async Task<long> LoadsAfterAGc()
            {
                for (int r = 0; r < 5; r++) { await Task.Delay(20); GC.Collect(); GC.WaitForPendingFinalizers(); GC.Collect(); }
                long before = accelerator.LoadedKernelCount;
                await CacheRelease_LoadRunAndDrop(accelerator, load, 122);
                return accelerator.LoadedKernelCount - before;
            }
            await CacheRelease_LoadRunAndDrop(accelerator, load, 122);
            await CacheRelease_LoadRunAndDrop(accelerator, load, 122);
            for (int call = 3; call <= 5; call++)
                if (await LoadsAfterAGc() is > 0 and var loads) throw new Exception($"call {call} loaded {loads} kernel(s) again");
            accelerator.ClearCache(ClearCacheMode.Default);
            if (await LoadsAfterAGc() == 0) throw new Exception("ClearCache did not let the kernel go");
        });

        // Whoever disposes a kernel that it loaded gets a new one the next time, not the disposed one out of the cache.
        [TestMethod(Timeout = 180000)]
        public async Task KernelLifetime_ADisposedKernelIsLoadedAnew() => await RunTest(async accelerator =>
        {
            const int n = 256;
            Action<Index1D, ArrayView<int>> method = CacheRelease_SaltKernel<CacheReleaseSalt23>;
            using var buf = accelerator.Allocate1D<int>(n);
            for (int round = 0; round < 3; round++)
            {
                using var kernel = accelerator.LoadAutoGroupedKernel(method.Method);
                var launch = kernel.CreateLauncherDelegate<Action<AcceleratorStream, Index1D, ArrayView<int>>>();
                buf.MemSetToZero();
                launch(accelerator.DefaultStream, n, buf.View);
                await accelerator.SynchronizeAsync();
                var got = await buf.CopyToHostAsync();
                for (int i = 0; i < n; i++)
                    if (got[i] != CacheRelease_Mix(i, 123) - 123) throw new Exception($"round {round}: element {i} is {got[i]}, expected {CacheRelease_Mix(i, 123) - 123}");
            }
        });

        [TestMethod(Timeout = 180000)]
        public async Task KernelLifetime_DroppedKernel_IsFreed_BrowserRebuildsFromArtifactWithoutCompiling() => await RunTest(async accelerator =>
        {
            bool browser = accelerator is SpawnDev.ILGPU.WebGPU.WebGPUAccelerator
                || accelerator is SpawnDev.ILGPU.Wasm.WasmAccelerator
                || accelerator is SpawnDev.ILGPU.WebGL.WebGLAccelerator;
            if (browser && !ShaderArtifactCache.Enabled)
                throw new Exception("ShaderArtifactCache.Enabled is false in this lane; this test needs the default (true)");
            // CUDA with the kernel store on (off by default): the reload takes the PTX from the store
            bool stored = accelerator is global::ILGPU.Runtime.Cuda.CudaAccelerator && CudaKernelStore.Enabled;
            var report = new List<string>();
            foreach (bool release in new[] { false, true })
            {
                int salt = release ? 121 : 120;
                Func<Action<Index1D, ArrayView<int>>> load = release
                    ? () => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_SaltKernel<CacheReleaseSalt21>)
                    : () => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_SaltKernel<CacheReleaseSalt20>);

                var launcher = await CacheRelease_LoadRunAndDrop(accelerator, load, salt);
                if (release) accelerator.ReleaseCompilerCaches();
                await CacheRelease_CollectUntilDead(accelerator, launcher);

                long loaded0 = accelerator.LoadedKernelCount, compiled0 = accelerator.CompiledKernelCount;
                long irSkipped0 = ShaderArtifactCache.IrSkippedHits;
                if (stored) await CudaKernelStore.FlushAsync();
                int storeHits0 = CudaKernelStore.Hits;
                var sw = System.Diagnostics.Stopwatch.StartNew();
                await CacheRelease_LoadRunAndDrop(accelerator, load, salt); // checks the output again
                double ms = sw.Elapsed.TotalMilliseconds;
                long loaded = accelerator.LoadedKernelCount - loaded0, compiled = accelerator.CompiledKernelCount - compiled0;
                long irSkipped = ShaderArtifactCache.IrSkippedHits - irSkipped0;
                string mode = release ? "after ReleaseCompilerCaches" : "without a release";

                // weak lifetime on EVERY backend: the accelerator no longer held the kernel, so the reload went to the backend
                if (loaded != 1)
                    throw new Exception($"{accelerator.AcceleratorType} ({mode}): the kernel outlived its owner - the reload was served by the accelerator's own cache (backend loads {loaded}, expected 1)");
                if (browser)
                {
                    // rebuilt from the artifact before any IR was built: no compile at all
                    if (compiled != 0 || irSkipped != 1)
                        throw new Exception($"{accelerator.AcceleratorType} ({mode}): expected a pre-IR artifact rebuild (compiled 0, IR-skipped hits 1), got compiled {compiled}, IR-skipped hits {irSkipped}");
                }
                else if (stored)
                {
                    if (compiled != 0 || CudaKernelStore.Hits - storeHits0 != 1)
                        throw new Exception($"{accelerator.AcceleratorType} ({mode}): expected the reload to come from CudaKernelStore (compiled 0, hits 1), got compiled {compiled}, hits {CudaKernelStore.Hits - storeHits0}");
                }
                else if (compiled != 1)
                    throw new Exception($"{accelerator.AcceleratorType} ({mode}): expected the reload to compile once, compiled {compiled}");
                report.Add($"{mode}: loads {loaded}, compiles {compiled}, IR-skipped {irSkipped}, {ms:F1} ms");
            }
            Console.WriteLine($"[report] {accelerator.AcceleratorType} dropped kernel reloaded after GC: " + string.Join("; ", report));
        });

        static int FailedCompile_BadHelper(int x)
        {
            var sb = new System.Text.StringBuilder();   // a class allocation: the IL frontend rejects it
            sb.Append(x);
            return sb.Length;
        }
        static void FailedCompile_BadKernel(Index1D i, ArrayView<int> o) { o[i] = FailedCompile_BadHelper(i); }
        static int FailedCompile_GoodHelper(int x)
        {
            int h = x;
            for (int r = 0; r < 3; r++) h = (h & 1) != 0 ? h * 3 + 1 : h >> 1;
            return h;
        }
        static void FailedCompile_GoodKernel(Index1D i, ArrayView<int> o) { o[i] = FailedCompile_GoodHelper(i) + 5; }

        // A kernel that fails to compile must leave the context able to compile the next one (5.4.46). The frontend left the
        // methods of a failed compile declared with half-built bodies and never optimized, so every later compile in the
        // context tried to optimize them too and crashed (NullReferenceException in IfConversion): after ONE failed kernel,
        // no kernel new to the context could be loaded any more (the DemoConsole scan: 250 of 799 suite kernels failed only
        // because an earlier one had). Both kernels here call a helper of their own, so the rollback covers callees too.
        [TestMethod(Timeout = 180000)]
        public async Task Context_FailedKernelCompile_NextNewKernelStillCompiles() => await RunTest(async accelerator =>
        {
            string failure = "no exception (this backend did not reject it)";
            try { accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(FailedCompile_BadKernel); }
            catch (Exception ex) { failure = ex.GetType().Name; }

            const int n = 256;
            using var buf = accelerator.Allocate1D<int>(n);
            var good = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(FailedCompile_GoodKernel);
            good(n, buf.View);
            var got = await buf.CopyToHostAsync();
            for (int i = 0; i < n; i++)
                if (got[i] != FailedCompile_GoodHelper(i) + 5) throw new Exception($"element {i} is {got[i]}, expected {FailedCompile_GoodHelper(i) + 5}");

            // and the failed kernel fails the same way again (its methods were rolled back, not left half-built)
            string again = "no exception";
            try { accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(FailedCompile_BadKernel); }
            catch (Exception ex) { again = ex.GetType().Name; }
            if (again != failure) throw new Exception($"the failed kernel failed with {failure} first and {again} the second time");
            Console.WriteLine($"[report] {accelerator.AcceleratorType} failed kernel ({failure}), then a new kernel compiled and ran");
        });

        // A helper called by a kernel that fails AFTER the call (a class allocation, rejected by the IL frontend).
        static int FailedCaller_Helper(int x) => (x * 7) ^ (x >> 1);
        static void FailedCaller_BadKernel(Index1D i, ArrayView<int> o)
        {
            o[i] = FailedCaller_Helper(i);
            o[i] += new System.Text.StringBuilder().Length;
        }
        static void FailedCaller_GoodKernel(Index1D i, ArrayView<int> o) { o[i] = FailedCaller_Helper(i) + 3; }

        // A failed kernel must leave the helpers it CALLED usable (5.4.49): the call declared the helper, the failure cleared
        // the queue that would have generated its body, and the context kept a declared method without a body. Every later
        // kernel calling it crashed (NullReferenceException in DeadCodeElimination; 1,054 of 1,098 SpawnDev.Codecs kernels
        // after one unsupported one, 2026-11-24). The helper is not one of the failed kernel's own methods, so 5.4.46's
        // rollback missed it.
        [TestMethod(Timeout = 180000)]
        public async Task Context_FailedKernelCompile_HelperItCalledStillUsable() => await RunTest(async accelerator =>
        {
            string failure = "no exception (this backend did not reject it)";
            try { accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(FailedCaller_BadKernel); }
            catch (Exception ex) { failure = ex.GetType().Name; }

            const int n = 128;
            using var buf = accelerator.Allocate1D<int>(n);
            var good = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(FailedCaller_GoodKernel);
            good(n, buf.View);
            var got = await buf.CopyToHostAsync();
            for (int i = 0; i < n; i++)
                if (got[i] != FailedCaller_Helper(i) + 3) throw new Exception($"element {i} is {got[i]}, expected {FailedCaller_Helper(i) + 3}");
            Console.WriteLine($"[report] {accelerator.AcceleratorType} failed kernel ({failure}); a kernel calling the same helper compiled and ran");
        });

        // A helper that stays a function in the shader (WGSL Name_{method id}, GLSL fn_{Name}_{method id}): its name came from
        // the IR method id, which moves on after every compile.
        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
        static int SameText_Helper(int x, int salt)
        {
            int h = x ^ salt;
            for (int r = 0; r < 3; r++) h = (h << 3) ^ (h >> 2) ^ r;
            return h;
        }
        static void SameText_KernelA(Index1D i, ArrayView<int> o) { o[i] = SameText_Helper(i, 11); }
        static void SameText_KernelB(Index1D i, ArrayView<int> o) { o[i] = SameText_Helper(i, 22) + 1; }

        // The same kernel compiled again must give byte-identical shader text (5.4.46). WebGPU: the WGSL keys the accelerator's
        // compiled-shader cache and the browser's pipeline cache. WebGL: the GLSL picks the glWorker program id, so the worker
        // reuses the program it linked. Names built from IR node ids (helper functions, labels, structs, ids in comments) made
        // the text depend on what the context compiled before, so a kernel compiled again after its owner was collected missed
        // the cache, kept a duplicate pipeline / program and paid another browser shader compile (ML 2026-11-23: an LLM switched
        // away and back took the WebGPU cache from 57 to 75 shaders). And the IR itself: a kernel optimized in one pass with a
        // helper new to the context inlined the helper's RAW IR, a kernel compiled after another caller inlined its OPTIMIZED
        // IR (IRContext.Optimize now goes callees first). Each pair: A from an empty IR cache, then B alone (sharing A's
        // helper), then A again, through the accelerator's own backend with the artifact cache off so both A's really compile.
        [TestMethod(Timeout = 180000)]
        public async Task BrowserShader_SameKernelCompiledAgain_ByteIdenticalText() => await RunTest(async accelerator =>
        {
            Func<System.Reflection.MethodInfo, (string Text, int ProgramId)> compile = accelerator switch
            {
                SpawnDev.ILGPU.WebGPU.WebGPUAccelerator webgpu => m => (((SpawnDev.ILGPU.WebGPU.Backend.WebGPUCompiledKernel)webgpu.Backend.Compile(
                    global::ILGPU.Backends.EntryPoints.EntryPointDescription.FromImplicitlyGroupedKernel(m), KernelSpecialization.Empty)).WGSLSource, 0),
                SpawnDev.ILGPU.WebGL.WebGLAccelerator webgl => m =>
                {
                    var k = (SpawnDev.ILGPU.WebGL.Backend.WebGLCompiledKernel)webgl.Backend.Compile(
                        global::ILGPU.Backends.EntryPoints.EntryPointDescription.FromImplicitlyGroupedKernel(m), KernelSpecialization.Empty);
                    return (k.GLSLSource, k.ProgramId);
                },
                _ => throw new UnsupportedTestException("WebGPU / WebGL (their shader text keys the compiled-shader / program caches)"),
            };
            bool savedCache = ShaderArtifactCache.Enabled;
            ShaderArtifactCache.Enabled = false;
            try
            {
                var report = new List<string>();
                foreach (var (a, b, name) in new (Delegate, Delegate, string)[]
                {
                    ((Action<Index1D, ArrayView<int>>)CacheRelease_KernelA, (Action<Index1D, ArrayView<int>>)CacheRelease_KernelB, "inlined helper"),
                    ((Action<Index1D, ArrayView<int>>)SameText_KernelA, (Action<Index1D, ArrayView<int>>)SameText_KernelB, "helper function"),
                })
                {
                    accelerator.ReleaseCompilerCaches();
                    var first = compile(a.Method);
                    accelerator.ReleaseCompilerCaches();
                    compile(b.Method);
                    var again = compile(a.Method);
                    if (first.Text != again.Text)
                    {
                        int d = 0;
                        while (d < Math.Min(first.Text.Length, again.Text.Length) && first.Text[d] == again.Text[d]) d++;
                        int from = Math.Max(0, d - 80);
                        throw new Exception($"{name}: recompiled shader differs at {d}: first >>>{first.Text.Substring(from, Math.Min(200, first.Text.Length - from))}<<< again >>>{again.Text.Substring(from, Math.Min(200, again.Text.Length - from))}<<<");
                    }
                    if (first.ProgramId != again.ProgramId)
                        throw new Exception($"{name}: the same GLSL got program id {first.ProgramId} and then {again.ProgramId}");
                    report.Add($"{name} {first.Text.Length} chars");
                }

                // and they still run: the canonical names are consistent in the text the GPU compiles
                const int n = 1024;
                using var buf = accelerator.Allocate1D<int>(n);
                var ka = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CacheRelease_KernelA);
                ka(n, buf.View);
                var got = await buf.CopyToHostAsync();
                for (int i = 0; i < n; i++)
                    if (got[i] != CacheRelease_Mix(i, 1)) throw new Exception($"inlined helper: element {i} is {got[i]}, expected {CacheRelease_Mix(i, 1)}");
                var kb = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(SameText_KernelB);
                kb(n, buf.View);
                got = await buf.CopyToHostAsync();
                for (int i = 0; i < n; i++)
                    if (got[i] != SameText_Helper(i, 22) + 1) throw new Exception($"helper function: element {i} is {got[i]}, expected {SameText_Helper(i, 22) + 1}");
                Console.WriteLine($"[report] {accelerator.AcceleratorType} same kernel compiled again: byte-identical ({string.Join(", ", report)})");
            }
            finally { ShaderArtifactCache.Enabled = savedCache; }
        });
    }
}
