using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.ILGPU.WebGPU.Backend;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Byte-identical-to-runtime guard for the offline ShaderCompiler (precompiled-shaders Layer 1).
    // ShaderCompiler.Generate(profile-of-this-device) must equal the WGSL the LIVE WebGPU backend
    // emits for the same kernel - the correctness guarantee that a precompiled/cached artifact is a
    // faithful stand-in for runtime generation. WebGPU-only (WGSL string comparison). Observe-the-diff
    // form: on mismatch it reports the first divergence (e.g. a @workgroup_size from the auto-grouped
    // runtime vs the offline default) so we can pin the specialization rather than guess.
    public abstract partial class BackendTestBase
    {
        private static void PrecompiledShaders_DoubleKernel(
            Index1D i, ArrayView<float> input, ArrayView<float> output)
            => output[i] = input[i] * 2f;

        [TestMethod]
        public async Task PrecompiledShaders_OfflineWGSL_MatchesRuntime() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webgpu)
                throw new UnsupportedTestException("WebGPU-only WGSL byte-identical comparison.");

            // Capture the live WGSL the device's backend emits for this kernel.
            string? liveWgsl = null;
            Action<string, string, WGSLEntry> handler = (name, wgsl, info) =>
            {
                if (name.Contains("PrecompiledShaders_DoubleKernel", StringComparison.Ordinal))
                    liveWgsl = wgsl;
            };
            WebGPUBackend.OnShaderCompiled += handler;
            try
            {
                _ = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(
                    PrecompiledShaders_DoubleKernel);
            }
            finally { WebGPUBackend.OnShaderCompiled -= handler; }

            if (liveWgsl is null)
                throw new Exception("Did not capture live WGSL via OnShaderCompiled (kernel name not matched).");

            // Build a profile from THIS device's ACTUAL enabled features and generate OFFLINE.
            var profile = CapabilityProfiles.FromAccelerator(webgpu, webgpu.EnabledFeatures);
            var offline = ShaderCompiler.Generate(
                (Action<Index1D, ArrayView<float>, ArrayView<float>>)PrecompiledShaders_DoubleKernel,
                profile);
            var offlineWgsl = offline.Source ?? "";

            if (offlineWgsl != liveWgsl)
            {
                int min = Math.Min(offlineWgsl.Length, liveWgsl.Length);
                int diff = 0;
                while (diff < min && offlineWgsl[diff] == liveWgsl[diff]) diff++;
                int from = Math.Max(0, diff - 40);
                string ctxLive = liveWgsl.Substring(from, Math.Min(90, liveWgsl.Length - from));
                string ctxOff = offlineWgsl.Substring(from, Math.Min(90, offlineWgsl.Length - from));
                throw new Exception(
                    $"Offline WGSL != runtime. offlineLen={offlineWgsl.Length} liveLen={liveWgsl.Length} " +
                    $"firstDiff@{diff} features=[{string.Join(",", webgpu.EnabledFeatures)}] " +
                    $"offlineGroup={offline.Metadata.GroupSize}. " +
                    $"LIVE>>>{ctxLive}<<< OFFLINE>>>{ctxOff}<<<");
            }
        });

        // Scalar-parameter kernel: `mul` packs into _scalar_params via the ScalarPackingManifest,
        // which is codegen metadata NOT recoverable from the WGSL text. If the runtime cache fails
        // to carry/reconstruct it, this dispatch silently produces garbage. This test is the
        // dispatch-correctness proof for the precompiled cache hit path (Layer 3).
        private static void PrecompiledShaders_ScaleKernel(
            Index1D i, ArrayView<float> input, ArrayView<float> output, float mul)
            => output[i] = input[i] * mul;

        [TestMethod]
        public async Task PrecompiledShaders_RuntimeCache_HitProducesCorrectDispatch() =>
            await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator)
                throw new UnsupportedTestException("WebGPU-only runtime cache test.");

            ShaderArtifactCache.Clear();
            ShaderArtifactCache.ResetStats();

            const int n = 256;
            const float mul = 3f;
            var src = new float[n];
            for (int i = 0; i < n; i++) src[i] = i;
            using var inBuf = accelerator.Allocate1D(src);
            using var outBuf = accelerator.Allocate1D<float>(n);

            // (1) WARM: first load runs codegen (cache MISS) and warm-registers the artifact.
            var k1 = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, float>(
                PrecompiledShaders_ScaleKernel);
            k1((Index1D)n, inBuf.View, outBuf.View, mul);
            await accelerator.SynchronizeAsync();
            var r1 = await outBuf.CopyToHostAsync<float>();
            for (int i = 0; i < n; i++)
                if (MathF.Abs(r1[i] - src[i] * mul) > 1e-3f)
                    throw new Exception($"WARM dispatch wrong @{i}: {r1[i]} != {src[i] * mul}");
            if (ShaderArtifactCache.Misses == 0)
                throw new Exception("Expected a cache MISS on the first compile.");

            // (2) Clear the FRAMEWORK kernel cache so the next load re-enters Backend.Compile,
            // where our precompiled cache now HITS (it is a separate static, untouched by ClearCache).
            accelerator.ClearCache(ClearCacheMode.Everything);
            long hitsBefore = ShaderArtifactCache.Hits;

            var k2 = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, float>(
                PrecompiledShaders_ScaleKernel);
            if (ShaderArtifactCache.Hits <= hitsBefore)
                throw new Exception(
                    $"Expected a precompiled-cache HIT after ClearCache; hits={ShaderArtifactCache.Hits} " +
                    $"misses={ShaderArtifactCache.Misses} count={ShaderArtifactCache.Count}.");

            // (3) Dispatch the RECONSTRUCTED kernel — must be correct (proves the cached metadata,
            // esp. the scalar packing, rebuilt a faithful kernel).
            using var outBuf2 = accelerator.Allocate1D<float>(n);
            k2((Index1D)n, inBuf.View, outBuf2.View, mul);
            await accelerator.SynchronizeAsync();
            var r2 = await outBuf2.CopyToHostAsync<float>();
            for (int i = 0; i < n; i++)
                if (MathF.Abs(r2[i] - src[i] * mul) > 1e-3f)
                    throw new Exception(
                        $"RECONSTRUCTED (cache-hit) dispatch WRONG @{i}: {r2[i]} != {src[i] * mul} " +
                        "— cached codegen metadata (scalar packing) did not rebuild a faithful kernel.");
        });

        // A LIBRARY that ships its kernels precompiled inside its own DLL (SpawnDevPrecompilePackaging=Embedded, the shape
        // ML / Codecs use): with NO setup by the app (no manifest, no fetch, no Configure), the first load of the library's
        // kernel registers the library's embedded shaders and HITS, then dispatches correctly. The library is
        // SpawnDev.ILGPU.EmbeddedShadersTestLib, precompiled at build for the three WebGPU presets; this device's profile must
        // match one of them (a preset no real device matches would make every library's embedded shaders dead weight).
        [TestMethod]
        public async Task PrecompiledShaders_EmbeddedLibrary_HitsWithNoSetup() =>
            await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webgpu)
                throw new UnsupportedTestException("WebGPU-only (the library embeds WebGPU profiles).");
            var libAssembly = typeof(SpawnDev.ILGPU.EmbeddedShadersTestLib.EmbeddedKernels).Assembly;
            var bundle = EmbeddedShaderBundles.Get(libAssembly)
                ?? throw new Exception($"{libAssembly.GetName().Name} has no readable embedded shader bundle (resource {EmbeddedShaderBundles.ResourceName}).");
            var deviceKey = CapabilityProfiles.FromAccelerator(webgpu, webgpu.EnabledFeatures).ToCacheKeyString();
            bool shipped = false;
            foreach (var e in bundle.Entries) shipped |= ProfileKeyMatch.Matches(deviceKey, e.Meta.ProfileCacheKey, e.Wildcards);
            if (!shipped)
                throw new Exception($"no embedded shader matches this device's profile. device={deviceKey} embedded=[{string.Join(" | ", System.Linq.Enumerable.Select(bundle.Entries, e => e.Meta.ProfileName + ": " + e.Meta.ProfileCacheKey))}]");

            ShaderArtifactCache.Clear();   // forgets the library's registration too, as a new page would start
            ShaderArtifactCache.ResetStats();
            accelerator.ClearCache(ClearCacheMode.Everything);   // re-enter Backend.Compile, where the cache is consulted

            const int n = 300;
            var src = new float[n];
            for (int i = 0; i < n; i++) src[i] = i * 0.5f;
            using var buf = accelerator.Allocate1D(src);
            var k = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, float>(SpawnDev.ILGPU.EmbeddedShadersTestLib.EmbeddedKernels.ScaleAddThree);
            if (ShaderArtifactCache.Hits < 1 || ShaderArtifactCache.Misses != 0)
                throw new Exception($"the library's embedded shader was not used: hits={ShaderArtifactCache.Hits} misses={ShaderArtifactCache.Misses} (device {deviceKey})");
            k((Index1D)n, buf.View, 2f);
            var r = await buf.CopyToHostAsync<float>();
            for (int i = 0; i < n; i++)
                if (MathF.Abs(r[i] - (src[i] * 2f + 3f)) > 1e-4f)
                    throw new Exception($"embedded-shader dispatch WRONG @{i}: {r[i]} != {src[i] * 2f + 3f}");
            Console.WriteLine($"[ShaderExport] embedded library shader hit with no setup ({bundle.Entries.Count} shipped, device {deviceKey[..Math.Min(40, deviceKey.Length)]}...)");
        });

        // A library's shaders stay packed inside its DLL until one is needed: a library can carry many megabytes of them, of which
        // a device uses a few (SpawnDev.Codecs 1.1.20: 82 shaders, 22 MB; as strings they took 40 MB more, for good).
        [TestMethod]
        public async Task PrecompiledShaders_EmbeddedLibrary_UnpacksOnlyWhatIsUsed() =>
            await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator)
                throw new UnsupportedTestException("WebGPU-only (the library embeds WebGPU profiles).");
            var lib = typeof(SpawnDev.ILGPU.EmbeddedShadersTestLib.EmbeddedKernels).Assembly;
            // a bundle of this test's own: nobody has asked it for anything yet
            var fresh = EmbeddedShaderBundles.Read(() => lib.GetManifestResourceStream(EmbeddedShaderBundles.ResourceName))
                ?? throw new Exception($"{lib.GetName().Name} has no readable resource {EmbeddedShaderBundles.ResourceName}");
            if (fresh.Entries.Count < 2) throw new Exception($"the test needs a library with two shaders, this one has {fresh.Entries.Count}");
            foreach (var e in fresh.Entries)
                if (e.PackedSource is null || e.PackedSource.IsRead) throw new Exception($"{e.Meta.KernelId}: {(e.PackedSource is null ? "no text" : "unpacked before anybody asked for it")}");
            var text = fresh.Entries[0].Source!;
            if (!text.Contains("@compute", StringComparison.Ordinal)) throw new Exception("the first shader's text is no WGSL: " + text[..Math.Min(200, text.Length)]);
            if (!ReferenceEquals(text, fresh.Entries[0].Source)) throw new Exception("the text was unpacked twice");
            for (int i = 1; i < fresh.Entries.Count; i++)
                if (fresh.Entries[i].PackedSource!.IsRead) throw new Exception($"asking for shader 0 unpacked shader {i}, too");

            // the bundle ILGPU itself uses: loading a kernel unpacks that kernel's shader and no other
            var used = EmbeddedShaderBundles.Get(lib)!;
            var before = used.Entries.Where(e => e.PackedSource!.IsRead).ToHashSet();
            ShaderArtifactCache.Clear();
            ShaderArtifactCache.ResetStats();
            accelerator.ClearCache(ClearCacheMode.Everything);
            using var buf = accelerator.Allocate1D(new float[] { 1, 2, 3, 4 });
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, float>(SpawnDev.ILGPU.EmbeddedShadersTestLib.EmbeddedKernels.ScaleAddThree)((Index1D)4, buf.View, 2f);
            var r = await buf.CopyToHostAsync<float>();
            if (ShaderArtifactCache.Hits < 1) throw new Exception("the library's shader was not used");
            if (r[0] != 5f || r[3] != 11f) throw new Exception($"wrong result: {r[0]}, {r[3]}");
            if (!used.Entries.Any(e => e.PackedSource!.IsRead && e.Meta.KernelId.Contains("ScaleAddThree", StringComparison.Ordinal))) throw new Exception("the used shader does not count as unpacked: the check sees nothing");
            foreach (var e in used.Entries)
                if (e.PackedSource!.IsRead && !before.Contains(e) && !e.Meta.KernelId.Contains("ScaleAddThree", StringComparison.Ordinal))
                    throw new Exception($"loading ScaleAddThree unpacked {e.Meta.KernelId}, too");
        });

        // The resource a library's shaders are stored in: what is written is read back, the JSON of a library built before 5.4.98 is
        // still read, and bytes that are no bundle give null (the kernels are generated then).
        [TestMethod]
        public async Task PrecompiledShaders_BundleFormat_RoundTrips()
        {
            await Task.CompletedTask;
            static EmbeddedShaderBundleEntry Entry(string kernel, string backend, string? source, byte[]? binary) => new()
            {
                Meta = new ShaderArtifactMeta { KernelId = kernel, Backend = backend, ProfileCacheKey = "key of " + kernel },
                Wildcards = new() { "f16" }, SpecKey = "128", EntryPointName = "Kernel_" + kernel, Source = source, Binary = binary,
            };
            var random = new Random(5);
            var module = new byte[5000];
            random.NextBytes(module);
            var bundle = new EmbeddedShaderBundle { CodegenVersion = ShaderArtifactSerializer.CodegenVersion };
            bundle.Entries.Add(Entry("A", "WebGPU", string.Concat(Enumerable.Range(0, 3000).Select(i => $"  let v{i % 40} = a[{i % 8}u] * 2.0f;\n")), null));
            bundle.Entries.Add(Entry("B", "WebGPU", "", null));
            bundle.Entries.Add(Entry("C", "Wasm", null, module));
            bundle.Entries.Add(Entry("D", "WebGL", "// \u00e4\u20ac\U0001F596 \"quoted\" \\", null));
            bundle.Entries.Add(Entry("E", "Wasm", "(module)", Array.Empty<byte>()));
            bundle.Entries.Add(Entry("F", "WebGPU", null, null));

            void Check(EmbeddedShaderBundle? read, bool packed, string what)
            {
                if (read is null) throw new Exception($"{what}: not read");
                if (read.CodegenVersion != bundle.CodegenVersion || read.Entries.Count != bundle.Entries.Count) throw new Exception($"{what}: version {read.CodegenVersion}, {read.Entries.Count} entries");
                if (packed && read.Entries.Any(e => e.PackedSource is { IsRead: true } || e.PackedBinary is { IsRead: true })) throw new Exception($"{what}: unpacked before anybody asked");
                for (int i = read.Entries.Count - 1; i >= 0; i--)   // from the back: no shader depends on the one before it
                {
                    EmbeddedShaderBundleEntry a = bundle.Entries[i], b = read.Entries[i];
                    if (a.Source != b.Source) throw new Exception($"{what}: another text in {a.Meta.KernelId}");
                    if (a.Binary is null != b.Binary is null || (a.Binary is not null && !a.Binary.AsSpan().SequenceEqual(b.Binary))) throw new Exception($"{what}: another module in {a.Meta.KernelId}");
                    if (a.Meta.KernelId != b.Meta.KernelId || a.Meta.ProfileCacheKey != b.Meta.ProfileCacheKey || a.SpecKey != b.SpecKey || a.EntryPointName != b.EntryPointName || b.Wildcards is not ["f16"])
                        throw new Exception($"{what}: another record in {a.Meta.KernelId}");
                }
            }
            var bytes = EmbeddedShaderBundles.Serialize(bundle);
            Check(EmbeddedShaderBundles.Deserialize(new MemoryStream(bytes)), packed: true, "the resource");
            if (bytes.Length > module.Length + bundle.Entries[0].Source!.Length / 5) throw new Exception($"{bytes.Length} bytes for {module.Length} random ones and a text of {bundle.Entries[0].Source!.Length}: not packed");
            Check(EmbeddedShaderBundles.Deserialize(new MemoryStream(System.Text.Json.JsonSerializer.SerializeToUtf8Bytes(bundle, EmbeddedShaderBundleJsonContext.Default.EmbeddedShaderBundle))), packed: false, "JSON");
            Check(EmbeddedShaderBundles.Deserialize(new MemoryStream(EmbeddedShaderBundles.Serialize(EmbeddedShaderBundles.Deserialize(new MemoryStream(bytes))!))), packed: true, "written again");

            for (int length = 0; length < bytes.Length; length += length < 400 ? 1 : 97)
                if (EmbeddedShaderBundles.Deserialize(new MemoryStream(bytes, 0, length)) is not null) throw new Exception($"the first {length} of {bytes.Length} bytes were taken for a bundle");
            if (EmbeddedShaderBundles.Deserialize(new MemoryStream(bytes.Append((byte)0).ToArray())) is not null) throw new Exception("a byte too many was not noticed");
            var damaged = (byte[])bytes.Clone();
            damaged[^30] ^= 0x10;   // in the last module or text
            var broken = EmbeddedShaderBundles.Deserialize(new MemoryStream(damaged)) ?? throw new Exception("a damaged text must not cost the index");
            bool noticed = false;
            try { foreach (var e in broken.Entries) { _ = e.Source; _ = e.Binary; } }
            catch (Exception e) when (e is InvalidDataException or EndOfStreamException) { noticed = true; }
            if (!noticed) throw new Exception("a damaged text was handed out");
        }

        // An explicitly grouped kernel a library precompiles at its load's group size ([PrecompiledKernel(GroupSize = 128)]),
        // loaded with that specialization: the load hits the embedded shader, PrecompileStoredShadersAsync builds its pipeline
        // ahead (embedded shaders included, before any lookup), and the first dispatch at that group size uses that pipeline
        // as is (no workgroup-size rewrite, no pipeline built inside the queue). SD 1.5's nine heavy kernels were loaded
        // without a specialization and every first dispatch rewrote and built a pipeline (Lore's trace, 2026-12-11).
        [TestMethod]
        public async Task PrecompiledShaders_EmbeddedGroupSize_HitsAndFirstDispatchBuildsNothing() =>
            await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webgpu)
                throw new UnsupportedTestException("WebGPU-only (the library embeds WebGPU profiles).");
            ShaderArtifactCache.Clear();
            ShaderArtifactCache.ResetStats();
            accelerator.ClearCache(ClearCacheMode.Everything);
            webgpu.ClearShaderCache();

            if (await webgpu.PrecompileStoredShadersAsync() != 0)
                throw new Exception("PrecompileStoredShadersAsync() built embedded shaders by default (they are opt-in: a library ships kernels an app may not run)");
            int requested = await webgpu.PrecompileStoredShadersAsync(includeEmbedded: true);
            if (requested < 2) throw new Exception($"PrecompileStoredShadersAsync(includeEmbedded) requested {requested} pipelines; the test library embeds 2 kernels for this device");
            int pipelinesBefore = webgpu.CachedShaderCount;

            const int n = 1000, group = 128;
            var src = new float[n];
            for (int i = 0; i < n; i++) src[i] = i;
            using var buf = accelerator.Allocate1D(src);
            var k = accelerator.LoadStreamKernel<ArrayView<float>>(SpawnDev.ILGPU.EmbeddedShadersTestLib.EmbeddedKernels.GroupedAddOne, new KernelSpecialization(group, null));
            if (ShaderArtifactCache.Hits < 1 || ShaderArtifactCache.Misses != 0)
                throw new Exception($"the specialized load did not use the embedded shader: hits={ShaderArtifactCache.Hits} misses={ShaderArtifactCache.Misses}");
            k(new KernelConfig((n + group - 1) / group, group), buf.View);
            var r = await buf.CopyToHostAsync<float>();
            for (int i = 0; i < n; i++)
                if (r[i] != src[i] + 1f) throw new Exception($"embedded grouped dispatch WRONG @{i}: {r[i]} != {src[i] + 1f}");
            if (webgpu.CachedShaderCount != pipelinesBefore)
                throw new Exception($"the first dispatch built a pipeline ({pipelinesBefore} -> {webgpu.CachedShaderCount}): the prebuilt one was not used (workgroup-size rewrite?)");
            Console.WriteLine($"[ShaderExport] embedded group-size shader hit, prebuilt pipeline used ({requested} prebuilt)");
        });

        // 5.4.72 regression (Tuvok / Lore, 2026-12-11, RTX 2060: SD 1.5's first UNet call 0.7 -> 5.7 s): ML's heavy kernels come
        // from its embedded bundle, were never generated, so the store never recorded them, and the warm-up skips embedded
        // shaders by default - their first dispatches built pipelines in the queue again. The store now records the embedded
        // shaders a visit USED, and the next visit's PrecompileStoredShadersAsync() builds exactly those. Round trip: visit 1
        // uses ONE of the test library's two embedded kernels and exports the store; visit 2 imports it, warms up, and must
        // build exactly one pipeline (not the unused kernel's), and the first dispatch must build nothing.
        [TestMethod]
        public async Task PersistentStore_RecordsUsedEmbeddedShaders_NextVisitPrebuildsThem() =>
            await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webgpu)
                throw new UnsupportedTestException("WebGPU-only (pipelines).");
            const int n = 512, group = 128;
            var src = new float[n];
            for (int i = 0; i < n; i++) src[i] = 3 * i;
            using var buf = accelerator.Allocate1D(src);
            async Task RunGrouped()
            {
                var k = accelerator.LoadStreamKernel<ArrayView<float>>(SpawnDev.ILGPU.EmbeddedShadersTestLib.EmbeddedKernels.GroupedAddOne, new KernelSpecialization(group, null));
                k(new KernelConfig((n + group - 1) / group, group), buf.View);
                await accelerator.SynchronizeAsync();
            }

            // visit 1: a clean page uses the grouped kernel (an embedded hit), then the store is written
            ShaderArtifactCache.Clear();
            EmbeddedShaderBundles.SetLastVisitUses(null);
            accelerator.ClearCache(ClearCacheMode.Everything);
            webgpu.ClearShaderCache();
            await RunGrouped();
            string stored = ShaderArtifactSerializer.ExportCache();
            if (!stored.Contains("\"EmbeddedUsed\"") || !stored.Contains("GroupedAddOne"))
                throw new Exception("the store did not record the embedded shader the visit used");
            if (stored.Contains("ScaleAddThree"))
                throw new Exception("the store recorded an embedded shader the visit did not use");

            // visit 2: nothing built, nothing registered, the store imported
            webgpu.ClearShaderCache();
            accelerator.ClearCache(ClearCacheMode.Everything);
            ShaderArtifactCache.Clear();
            ShaderArtifactSerializer.ImportCache(stored);
            int before = webgpu.CachedShaderCount;
            int requested = await webgpu.PrecompileStoredShadersAsync();
            int built = webgpu.CachedShaderCount;
            if (requested != 1 || built != before + 1)
                throw new Exception($"the warm-up requested {requested} pipelines (built {built - before}); want exactly the 1 embedded shader the last visit used");
            ShaderArtifactCache.ResetStats();
            await RunGrouped();
            if (ShaderArtifactCache.Misses != 0) throw new Exception($"the grouped kernel was generated (misses {ShaderArtifactCache.Misses})");
            if (webgpu.CachedShaderCount != built)
                throw new Exception($"the first dispatch built a pipeline ({built} -> {webgpu.CachedShaderCount}): the prebuilt one was not used");
            var r = await buf.CopyToHostAsync<float>();
            for (int i = 0; i < n; i++)
                if (r[i] != src[i] + 2f) throw new Exception($"buf[{i}] = {r[i]}, want {src[i] + 2f}");
            Console.WriteLine("[ShaderExport] store recorded the used embedded shader; next visit prebuilt exactly it");
        });

        // The per-kernel first-visit path: PrecompileAsync(kernel, specialization) for exactly the kernels the app will run builds
        // that one pipeline (the embedded shader, nothing generated), and the specialized load's first dispatch uses it.
        [TestMethod]
        public async Task PrecompileAsync_Specialization_FirstDispatchUsesThePipeline() =>
            await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webgpu)
                throw new UnsupportedTestException("WebGPU-only (pipelines).");
            ShaderArtifactCache.Clear();
            ShaderArtifactCache.ResetStats();
            accelerator.ClearCache(ClearCacheMode.Everything);
            webgpu.ClearShaderCache();

            const int n = 700, group = 128;
            int before = webgpu.CachedShaderCount;
            await webgpu.PrecompileAsync((Action<ArrayView<float>>)SpawnDev.ILGPU.EmbeddedShadersTestLib.EmbeddedKernels.GroupedAddOne, new KernelSpecialization(group, null));
            int built = webgpu.CachedShaderCount;
            if (built != before + 1) throw new Exception($"PrecompileAsync(kernel, specialization) built {built - before} pipelines, want 1");
            if (ShaderArtifactCache.Hits < 1 || ShaderArtifactCache.Misses != 0)
                throw new Exception($"PrecompileAsync generated the kernel instead of using the embedded shader: hits={ShaderArtifactCache.Hits} misses={ShaderArtifactCache.Misses}");

            var src = new float[n];
            for (int i = 0; i < n; i++) src[i] = 2 * i;
            using var buf = accelerator.Allocate1D(src);
            var k = accelerator.LoadStreamKernel<ArrayView<float>>(SpawnDev.ILGPU.EmbeddedShadersTestLib.EmbeddedKernels.GroupedAddOne, new KernelSpecialization(group, null));
            k(new KernelConfig((n + group - 1) / group, group), buf.View);
            var r = await buf.CopyToHostAsync<float>();
            for (int i = 0; i < n; i++)
                if (r[i] != src[i] + 1f) throw new Exception($"dispatch WRONG @{i}: {r[i]} != {src[i] + 1f}");
            if (webgpu.CachedShaderCount != built)
                throw new Exception($"the first dispatch built a pipeline ({built} -> {webgpu.CachedShaderCount}): the precompiled one was not used");
            Console.WriteLine("[ShaderExport] PrecompileAsync(kernel, specialization) pipeline used by the first dispatch");
        });

        // Offline generation honours the profile's context settings (ctx:...), and an app context a library cannot know does
        // not cost its embedded shaders their match. (1) GLSL is generated differently under floating-point contraction (the
        // product of a*m+3 is wrapped so ANGLE cannot fuse it, unless the context opts in), so generating with ctx:fpcontract
        // must drop the wrap. (2) WGSL does not depend on contraction, so a WebGPU shader embedded without ctx:fpcontract
        // must still match a device whose context enables it (SpawnGen runs Codecs' kernels on ML's contracting context:
        // every embedded shader missed, Lore 2026-12-11).
        [TestMethod]
        public async Task PrecompiledShaders_ContextSettings_AppliedAndMatched() =>
            await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webgpu)
                throw new UnsupportedTestException("device-free checks, run once (WebGPU lane).");
            var method = typeof(SpawnDev.ILGPU.EmbeddedShadersTestLib.EmbeddedKernels).GetMethod(nameof(SpawnDev.ILGPU.EmbeddedShadersTestLib.EmbeddedKernels.ScaleAddThree))!;
            var plain = ShaderCompiler.Generate(method, CapabilityProfiles.WebGL2Baseline).Source ?? "";
            var contracted = ShaderCompiler.Generate(method, ProfileKeyMatch.With(CapabilityProfiles.WebGL2Baseline, addFeatures: new[] { "ctx:fpcontract" })).Source ?? "";
            const string wrap = "gl_VertexID >> 31";
            if (!plain.Contains(wrap)) throw new Exception("a default context did not wrap the product: the check cannot tell the settings apart");
            if (contracted.Contains(wrap)) throw new Exception("generating with ctx:fpcontract still wrapped the product: the profile's context settings were ignored");

            var bundle = EmbeddedShaderBundles.Get(typeof(SpawnDev.ILGPU.EmbeddedShadersTestLib.EmbeddedKernels).Assembly)
                ?? throw new Exception("the test library has no embedded shader bundle");
            var deviceKey = ProfileKeyMatch.With(CapabilityProfiles.FromAccelerator(webgpu, webgpu.EnabledFeatures), addFeatures: new[] { "ctx:fpcontract" }).ToCacheKeyString();
            bool any = false;
            foreach (var e in bundle.Entries) any |= ProfileKeyMatch.Matches(deviceKey, e.Meta.ProfileCacheKey, e.Wildcards);
            if (!any) throw new Exception("no embedded shader matches this device under a contracting context: " + EmbeddedShaderBundles.Explain(bundle == null ? null! : typeof(SpawnDev.ILGPU.EmbeddedShadersTestLib.EmbeddedKernels).Assembly, deviceKey));
            Console.WriteLine("[ShaderExport] ctx:fpcontract applied offline (GLSL) and matched (WGSL)");
            await Task.CompletedTask;
        });

        // The Layer-1 -> Layer-3 BRIDGE: an OFFLINE-generated artifact (what a build-time precompile +
        // manifest produces) must be HIT by the runtime load path and dispatch correctly. This proves
        // the offline ShaderCompiler.Generate output (WGSL + captured codegen metadata) is a faithful,
        // runtime-usable precompiled artifact - the whole point of build-time precompilation.
        [TestMethod]
        public async Task PrecompiledShaders_OfflineArtifact_HitsAndDispatches() =>
            await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webgpu)
                throw new UnsupportedTestException("WebGPU-only.");

            ShaderArtifactCache.Clear();
            ShaderArtifactCache.ResetStats();

            // Generate OFFLINE for this device's profile (no warm run) and register - exactly what a
            // build-time precompile + manifest does.
            var profile = CapabilityProfiles.FromAccelerator(webgpu, webgpu.EnabledFeatures);
            var km = ((Action<Index1D, ArrayView<float>, ArrayView<float>, float>)
                PrecompiledShaders_ScaleKernel).Method;
            var generated = ShaderCompiler.Generate(km, profile);
            ShaderArtifactCache.Register(km, generated);

            // Clear the FRAMEWORK kernel cache so the load below RE-ENTERS Backend.Compile (where the
            // precompiled cache is consulted). Without this, a prior test in the same run that already
            // compiled this kernel leaves it in ILGPU's framework cache -> the load returns that copy
            // without ever calling Backend.Compile -> our artifact is never looked up (order-dependent
            // false failure; the artifact cache is a SEPARATE static, untouched by ClearCache). Mirrors
            // PrecompiledShaders_RuntimeCache_HitProducesCorrectDispatch.
            accelerator.ClearCache(ClearCacheMode.Everything);

            const int n = 256;
            const float mul = 4f;
            var src = new float[n];
            for (int i = 0; i < n; i++) src[i] = i + 1;
            using var inBuf = accelerator.Allocate1D(src);
            using var outBuf = accelerator.Allocate1D<float>(n);

            long hitsBefore = ShaderArtifactCache.Hits;
            var k = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, float>(
                PrecompiledShaders_ScaleKernel);
            if (ShaderArtifactCache.Hits <= hitsBefore)
                throw new Exception(
                    $"Offline artifact NOT hit by runtime load (cache-key misalignment). " +
                    $"offlineKey={profile.ToCacheKeyString()} hits={ShaderArtifactCache.Hits} " +
                    $"misses={ShaderArtifactCache.Misses} count={ShaderArtifactCache.Count}. KEYS=[{ShaderArtifactCache.KeysSnapshot()}]");

            k((Index1D)n, inBuf.View, outBuf.View, mul);
            await accelerator.SynchronizeAsync();
            var r = await outBuf.CopyToHostAsync<float>();
            for (int i = 0; i < n; i++)
                if (MathF.Abs(r[i] - src[i] * mul) > 1e-3f)
                    throw new Exception($"Offline-artifact dispatch WRONG @{i}: {r[i]} != {src[i] * mul}");
        });

        // Reduction-codegen kernels for the offline AllReduce silent-zero guard below.
        private static void PrecompiledShaders_GroupReduceKernel(
            Index1D i, ArrayView<float> input, ArrayView<float> output)
        {
            int gid = Grid.GlobalIndex.X;
            float r = GroupExtensions.Reduce<float, AddFloat>(input[gid]);
            if (Group.IsFirstThread) output[0] = r;
        }

        private static void PrecompiledShaders_GroupAllReduceKernel(
            Index1D i, ArrayView<float> input, ArrayView<float> output)
        {
            int gid = Grid.GlobalIndex.X;
            output[gid] = GroupExtensions.AllReduce<float, AddFloat>(input[gid]);
        }

        // Regression guard (Geordi, 2026-06-13): the WGSL GenerateCode(MethodCall) reduction
        // smart-fallback once matched ONLY Name=="Reduce", so GroupExtensions.AllReduce that reached
        // the fallback emitted `target = f32(0); // Unmapped fallback` - a silent-ZERO precompiled
        // AllReduce shader. Assert the OFFLINE-generated Reduce / AllReduce WGSL is never the unmapped
        // stub AND is byte-identical to what the LIVE runtime emits for the same launch (explicitly
        // grouped, LoadStreamKernel). WebGPU-only.
        //
        // (This used to require subgroupAdd on a subgroups device. The offline compiler then ran without
        // the runtime's intrinsic remappings, and the LIVE runtime never took that path: with
        // EnableWebGPUAlgorithms, Group Reduce / AllReduce are WebGPUGroupExtensions' shared-memory
        // reduction - thread 0 folds the group sequentially - on every WebGPU device, measured
        // 2026-09-22. The offline shader now matches the runtime; the missing subgroup fast path is a
        // runtime performance gap of its own.)
        [TestMethod]
        public async Task PrecompiledShaders_OfflineAllReduce_IsRealReduction() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webgpu)
                throw new UnsupportedTestException("WebGPU-only WGSL reduction-codegen guard.");

            var live = new Dictionary<string, string>();
            Action<string, string, WGSLEntry> handler = (name, wgsl, info) =>
            {
                if (name.Contains("PrecompiledShaders_GroupAllReduceKernel", StringComparison.Ordinal)) live["AllReduce"] = wgsl;
                if (name.Contains("PrecompiledShaders_GroupReduceKernel", StringComparison.Ordinal)) live["Reduce"] = wgsl;
            };
            WebGPUBackend.OnShaderCompiled += handler;
            try
            {
                _ = accelerator.LoadStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(PrecompiledShaders_GroupAllReduceKernel);
                _ = accelerator.LoadStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(PrecompiledShaders_GroupReduceKernel);
            }
            finally { WebGPUBackend.OnShaderCompiled -= handler; }

            var profile = CapabilityProfiles.FromAccelerator(webgpu, webgpu.EnabledFeatures);
            var offline = new Dictionary<string, string>
            {
                ["AllReduce"] = ShaderCompiler.Generate(
                    (Action<Index1D, ArrayView<float>, ArrayView<float>>)PrecompiledShaders_GroupAllReduceKernel,
                    profile, null, explicitlyGrouped: true).Source ?? "",
                ["Reduce"] = ShaderCompiler.Generate(
                    (Action<Index1D, ArrayView<float>, ArrayView<float>>)PrecompiledShaders_GroupReduceKernel,
                    profile, null, explicitlyGrouped: true).Source ?? "",
            };
            foreach (var (op, wgsl) in offline)
            {
                if (wgsl.Contains("Unmapped", StringComparison.Ordinal))
                    throw new Exception($"Offline {op} WGSL contains the 'Unmapped' silent-zero stub (len={wgsl.Length}).");
                if (!live.TryGetValue(op, out var liveRaw))
                    throw new Exception($"Did not capture the live {op} WGSL via OnShaderCompiled.");
                // Inlined-helper and variable names carry IR ids (AllReduce_49) that depend on what
                // the context compiled before - normalize them; everything else must match.
                string Normalize(string w) => System.Text.RegularExpressions.Regex.Replace(w, @"\b([A-Za-z]\w*?)_\d+\b", "$1_#");
                string offlineWgsl = Normalize(wgsl), liveWgsl = Normalize(liveRaw);
                if (offlineWgsl != liveWgsl)
                {
                    int d = 0;
                    while (d < Math.Min(offlineWgsl.Length, liveWgsl.Length) && offlineWgsl[d] == liveWgsl[d]) d++;
                    int from = Math.Max(0, d - 40);
                    throw new Exception($"Offline {op} WGSL != runtime (offlineLen={offlineWgsl.Length} liveLen={liveWgsl.Length} firstDiff@{d}) " +
                        $"LIVE>>>{liveWgsl.Substring(from, Math.Min(90, liveWgsl.Length - from))}<<< OFFLINE>>>{offlineWgsl.Substring(from, Math.Min(90, offlineWgsl.Length - from))}<<<");
                }
            }
            await Task.CompletedTask;
        });

        // Drift guard (Seven, 2026-06-11): the runtime cache-LOOKUP profile
        // (WebGPUBackend.ProfileForThisBackend) and the registration/offline profile
        // (CapabilityProfiles.FromAccelerator) are two hand-maintained builders of the SAME device
        // profile. If they drift on ANY key field, an artifact registered with one is never found by
        // the other = a SILENT cache miss (exactly how the WarpSize=1-vs-32 drift surfaced). Assert the
        // KEY STRINGS are identical so a future drift fails LOUDLY with both keys printed, not as a
        // generic "offline artifact NOT hit".
        [TestMethod]
        public async Task PrecompiledShaders_ProfileBuilders_ProduceIdenticalKeyStrings() =>
            await RunTest(async accelerator =>
        {
            // the three browser backends carry the runtime cache hooks (Wasm and WebGL since 5.4.45)
            string lookupKey, registrationKey;
            if (accelerator is WebGPUAccelerator webgpu)
            {
                lookupKey = webgpu.Backend.ProfileForThisBackend().ToCacheKeyString();
                registrationKey = CapabilityProfiles.FromAccelerator(webgpu, webgpu.EnabledFeatures).ToCacheKeyString();
            }
            else if (accelerator is SpawnDev.ILGPU.Wasm.WasmAccelerator wasm)
            {
                lookupKey = wasm.Backend.ProfileForThisBackend().ToCacheKeyString();
                registrationKey = CapabilityProfiles.FromAccelerator(wasm).ToCacheKeyString();
            }
            else if (accelerator is SpawnDev.ILGPU.WebGL.WebGLAccelerator webgl)
            {
                lookupKey = webgl.Backend.ProfileForThisBackend().ToCacheKeyString();
                registrationKey = CapabilityProfiles.FromAccelerator(webgl).ToCacheKeyString();
            }
            else
                throw new UnsupportedTestException("browser backends only (the runtime shader-artifact cache hooks)");
            if (lookupKey != registrationKey)
                throw new Exception(
                    "Profile-key DRIFT: ProfileForThisBackend (cache lookup) and FromAccelerator " +
                    "(registration/offline) produce DIFFERENT cache keys -> precompiled artifacts will " +
                    $"never hit. lookup=[{lookupKey}] registration=[{registrationKey}]");
            await Task.CompletedTask;
        });

        // Static shared memory + a barrier, explicitly grouped: each group of 64 writes its tile reversed. The entry
        // point's SharedMemorySpecification is the one thing an early (pre-IR) cache hit cannot read off the IR.
        private static void PrecompiledShaders_SharedReverseKernel(ArrayView<float> input, ArrayView<float> output)
        {
            var tile = SharedMemory.Allocate<float>(64);
            int g = Grid.GlobalIndex.X;
            int t = Group.IdxX;
            tile[t] = input[g];
            Group.Barrier();
            output[g] = tile[63 - t];
        }

        // A session's compiled shaders persisted and restored (what an app such as a browser extension does with its
        // own storage): ExportCache -> clear -> ImportCache -> the kernels load as EARLY hits, i.e. before ILGPU builds
        // their IR (ShaderArtifactCache.IrSkippedHits), with zero misses, and dispatch correctly - the scalar packing
        // and the shared-memory kernel both come back from the exported metadata alone. An export from a different
        // SpawnDev.ILGPU build must import nothing.
        [TestMethod]
        public async Task PrecompiledShaders_ExportImport_EarlyHitSkipsIrAndDispatches() =>
            await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator)
                throw new UnsupportedTestException("WebGPU-only (the runtime cache hooks are WebGPU).");

            const int n = 256;
            const float mul = 5f;
            var src = new float[n];
            for (int i = 0; i < n; i++) src[i] = i * 0.5f + 1f;
            using var inBuf = accelerator.Allocate1D(src);

            async Task RunAndCheck(string phase)
            {
                var scale = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, float>(
                    PrecompiledShaders_ScaleKernel);
                var reverse = accelerator.LoadStreamKernel<ArrayView<float>, ArrayView<float>>(
                    PrecompiledShaders_SharedReverseKernel);
                using var scaled = accelerator.Allocate1D<float>(n);
                using var reversed = accelerator.Allocate1D<float>(n);
                scale((Index1D)n, inBuf.View, scaled.View, mul);
                reverse(new KernelConfig(n / 64, 64), inBuf.View, reversed.View);
                await accelerator.SynchronizeAsync();
                var rs = await scaled.CopyToHostAsync<float>();
                var rr = await reversed.CopyToHostAsync<float>();
                for (int i = 0; i < n; i++)
                {
                    if (MathF.Abs(rs[i] - src[i] * mul) > 1e-3f)
                        throw new Exception($"{phase}: scale WRONG @{i}: {rs[i]} != {src[i] * mul}");
                    int mirror = (i / 64) * 64 + (63 - i % 64);
                    if (rr[i] != src[mirror])
                        throw new Exception($"{phase}: shared-memory reverse WRONG @{i}: {rr[i]} != {src[mirror]}");
                }
            }

            // (1) compile (misses) and export
            ShaderArtifactCache.Clear();
            ShaderArtifactCache.ResetStats();
            accelerator.ClearCache(ClearCacheMode.Everything);
            await RunAndCheck("COMPILED");
            string json = ShaderArtifactSerializer.ExportCache();
            foreach (var name in new[] { "PrecompiledShaders_ScaleKernel", "PrecompiledShaders_SharedReverseKernel" })
                if (!json.Contains(name, StringComparison.Ordinal))
                    throw new Exception($"Export is missing {name} (stamp walk: {KernelSourceStamps.LastFailure ?? "no failure recorded"}). KEYS=[{ShaderArtifactCache.KeysSnapshot()}]");

            // (2) a fresh session's view: nothing cached, then the import
            ShaderArtifactCache.Clear();
            ShaderArtifactCache.ResetStats();
            int imported = ShaderArtifactSerializer.ImportCache(json);
            if (imported < 2) throw new Exception($"Imported {imported} artifacts, expected at least 2.");
            accelerator.ClearCache(ClearCacheMode.Everything);   // the loads below must re-enter Backend.Compile
            await RunAndCheck("IMPORTED");
            if (ShaderArtifactCache.IrSkippedHits < 2 || ShaderArtifactCache.Misses != 0)
                throw new Exception(
                    $"Expected both kernels as early (pre-IR) hits: irSkippedHits={ShaderArtifactCache.IrSkippedHits} " +
                    $"hits={ShaderArtifactCache.Hits} misses={ShaderArtifactCache.Misses}.");

            // (3) an export from another SpawnDev.ILGPU build is never trusted
            string foreign = json.Replace(   // as JSON writes it (the default encoder escapes the "+" of "+<commit>")
                System.Text.Json.JsonEncodedText.Encode(ShaderArtifactSerializer.LibraryVersion).ToString(), "0.0.0-other-build", StringComparison.Ordinal);
            if (foreign == json) throw new Exception("The export does not carry the library version.");
            ShaderArtifactCache.Clear();
            int foreignCount = ShaderArtifactSerializer.ImportCache(foreign);
            if (foreignCount != 0 || ShaderArtifactCache.Count != 0)
                throw new Exception($"An export from another build was imported ({foreignCount} artifacts).");

            // (4) 5.4.54: an export records the assemblies each shader was generated from (name + build id). The kernels live
            // in this test assembly, so it must be stamped with its current build id, beside SpawnDev.ILGPU.
            string testAssembly = typeof(BackendTestBase).Assembly.GetName().Name!;
            string testMvid = typeof(BackendTestBase).Assembly.ManifestModule.ModuleVersionId.ToString("N");
            if (!json.Contains(testMvid, StringComparison.Ordinal) || !json.Contains("\"" + testAssembly + "\"", StringComparison.Ordinal)
                || !json.Contains("\"SpawnDev.ILGPU\"", StringComparison.Ordinal))
                throw new Exception($"The export does not stamp the kernels' assembly ({testAssembly} {testMvid}) and SpawnDev.ILGPU.");

            // (4b) the stream forms write and read the same thing as the string forms (5.4.54: no export-sized string)
            using (var stream = new System.IO.MemoryStream())
            {
                ShaderArtifactCache.Clear();
                if (ShaderArtifactSerializer.ImportCache(json) < 2) throw new Exception("Re-import for the stream check failed.");
                ShaderArtifactSerializer.ExportCacheTo(stream);
                string streamed = System.Text.Encoding.UTF8.GetString(stream.ToArray());
                if (streamed != ShaderArtifactSerializer.ExportCache())
                    throw new Exception("ExportCacheTo(stream) wrote something other than ExportCache().");
                stream.Position = 0;
                ShaderArtifactCache.Clear();
                int fromStream = ShaderArtifactSerializer.ImportCacheFrom(stream);
                if (fromStream < 2) throw new Exception($"ImportCacheFrom(stream) registered {fromStream}, expected at least 2.");
            }

            // (5) the same export after the kernels' assembly was rebuilt (another build id): a shader of the old code must never
            // load. Both kernels are generated again (stale rejections, misses, no early hits) and compute correctly.
            string rebuilt = json.Replace(testMvid, Guid.NewGuid().ToString("N"), StringComparison.Ordinal);
            ShaderArtifactCache.Clear();
            ShaderArtifactCache.ResetStats();
            long staleBefore = ShaderArtifactCache.StaleRejected;
            if (ShaderArtifactSerializer.ImportCache(rebuilt) < 2) throw new Exception("The rebuilt-assembly export imported fewer than 2 entries.");
            accelerator.ClearCache(ClearCacheMode.Everything);
            await RunAndCheck("STALE IMPORT");
            long stale = ShaderArtifactCache.StaleRejected - staleBefore;
            if (stale < 2 || ShaderArtifactCache.IrSkippedHits != 0 || ShaderArtifactCache.Misses < 2)
                throw new Exception(
                    $"Shaders of a rebuilt assembly must not be used: staleRejected={stale} irSkippedHits={ShaderArtifactCache.IrSkippedHits} " +
                    $"hits={ShaderArtifactCache.Hits} misses={ShaderArtifactCache.Misses}.");
        });

        // A DelegateSpecialization kernel is emitted at runtime into a dynamic assembly. Its name is now a stable hash of
        // the kernel and its target, so the SAME specialization rewritten again (a fresh accelerator = a new launcher, the
        // case of every new session) has the same identity: it exports, imports and loads as an early (pre-IR) hit.
        [TestMethod]
        public async Task PrecompiledShaders_DelegateSpecialization_ExportsAndHitsAcrossRewrites()
        {
            ShaderArtifactCache.Clear();
            ShaderArtifactCache.ResetStats();
            const int len = 64;

            async Task<string?> RunOnFreshAccelerator(bool expectEarlyHit)
            {
                var (context, accelerator) = await CreateAcceleratorAsync();
                try
                {
                    if (accelerator is not WebGPUAccelerator)
                        throw new UnsupportedTestException("WebGPU-only (the runtime cache hooks are WebGPU).");
                    var src = new int[len];
                    for (int i = 0; i < len; i++) src[i] = i + 1;
                    using var buf = accelerator.Allocate1D(src);
                    long irSkippedBefore = ShaderArtifactCache.IrSkippedHits, missesBefore = ShaderArtifactCache.Misses;
                    var map = accelerator.LoadAutoGroupedStreamKernel<
                        Index1D, ArrayView<int>, DelegateSpecialization<Func<int, int>>>(MapKernel);
                    map((Index1D)len, buf.View, new DelegateSpecialization<Func<int, int>>(Negate));
                    await accelerator.SynchronizeAsync();
                    var r = await buf.CopyToHostAsync<int>();
                    for (int i = 0; i < len; i++)
                        if (r[i] != -(i + 1)) throw new Exception($"specialized kernel WRONG @{i}: {r[i]} != {-(i + 1)}");
                    if (expectEarlyHit && (ShaderArtifactCache.IrSkippedHits <= irSkippedBefore || ShaderArtifactCache.Misses != missesBefore))
                        throw new Exception(
                            $"The re-emitted specialization was not an early hit: irSkippedHits {irSkippedBefore}->{ShaderArtifactCache.IrSkippedHits}, " +
                            $"misses {missesBefore}->{ShaderArtifactCache.Misses}. KEYS=[{ShaderArtifactCache.KeysSnapshot()}]");
                    return expectEarlyHit ? null : ShaderArtifactSerializer.ExportCache();
                }
                finally
                {
                    accelerator.Dispose();
                    context.Dispose();
                }
            }

            var json = await RunOnFreshAccelerator(expectEarlyHit: false);
            if (json == null || !json.Contains("ILGPUDelegateSpec_MapKernel_", StringComparison.Ordinal))
                throw new Exception($"The DelegateSpecialization kernel was not exported. KEYS=[{ShaderArtifactCache.KeysSnapshot()}]");
            ShaderArtifactCache.Clear();
            ShaderArtifactCache.ResetStats();
            if (ShaderArtifactSerializer.ImportCache(json) < 1) throw new Exception("Nothing imported.");
            await RunOnFreshAccelerator(expectEarlyHit: true);
        }
    }
}
