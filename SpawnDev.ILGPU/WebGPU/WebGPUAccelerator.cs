using System.Diagnostics.CodeAnalysis;
using global::ILGPU;
using global::ILGPU.Backends;
using global::ILGPU.Runtime;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.ILGPU.WebGPU.Backend;
using System.Collections.Concurrent;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using Array = System.Array;

namespace SpawnDev.ILGPU.WebGPU
{
    /// <summary>
    /// WebGPU accelerator implementation for ILGPU.
    /// Provides kernel compilation and execution capabilities using WebGPU compute shaders.
    /// </summary>
    public class WebGPUAccelerator : KernelAccelerator<WebGPUCompiledKernel, WebGPUKernel>
    {
        #region Pre-compiled Regex Patterns

        // @workgroup_size(x[,y[,z]]) extraction
        private static readonly Regex s_workgroupSizePattern =
            new(@"@workgroup_size\((\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?\)",
                RegexOptions.Compiled);

        // const workgroup_size declaration patching
        private static readonly Regex s_constWorkgroupSizePattern =
            new(@"const workgroup_size : vec3<u32> = vec3<u32>\(\d+u, \d+u, \d+u\);",
                RegexOptions.Compiled);

        // (The per-dispatch dispatch-log @workgroup_size parse now reads the memoized
        //  WebGPUCompiledKernel.CompiledWorkgroupSize instead of a regex.)

        #endregion

        /// <summary>
        /// The WGSL a dispatch with group size (x, y, z) compiles: the kernel's source with @workgroup_size and the workgroup_size constant
        /// rewritten when they differ from the compiled size. ONE implementation for dispatch and <see cref="PrecompileAsync(Delegate, Index3D)"/>:
        /// a precompiled shader is found by its exact source text.
        /// </summary>
        private static string ResolveWorkgroupSource(WebGPUCompiledKernel compiledKernel, int x, int y, int z) =>
            ResolveWorkgroupSource(compiledKernel.WGSLSource, compiledKernel.CompiledWorkgroupSize, x, y, z, compiledKernel.EntryPoint?.Name);

        /// <summary>
        /// <see cref="ResolveWorkgroupSource(WebGPUCompiledKernel, int, int, int)"/> on a source text: the rewrite a dispatch at group
        /// size (x, y, z) applies, which the warm-up (<see cref="PrecompileStoredShadersAsync"/>) replays for the sizes the store
        /// recorded, so its pipeline is the one the dispatch asks for.
        /// </summary>
        internal static string ResolveWorkgroupSource(string wgslSource, (int X, int Y, int Z) compiled, int x, int y, int z, string? kernelName = null)
        {
            var (cx, cy, cz) = compiled;
            if (cx <= 0 || (cx == x && cy == y && cz == z)) return wgslSource;
            var wgMatch = s_workgroupSizePattern.Match(wgslSource);
            if (!wgMatch.Success) return wgslSource;
            if (WebGPUBackend.VerboseLogging)
            {
                WebGPUBackend.Log(
                    $"[WebGPU] WARNING: Runtime @workgroup_size patching: " +
                    $"compiled=({cx},{cy},{cz}), dispatch=({x},{y},{z}). " +
                    $"Kernel: {kernelName ?? "unknown"}. " +
                    $"Consider adding KernelSpecialization to LoadKernel.");
            }
            wgslSource = wgslSource.Replace(wgMatch.Value, $"@workgroup_size({x}, {y}, {z})");
            var constMatch = s_constWorkgroupSizePattern.Match(wgslSource);
            if (constMatch.Success)
                wgslSource = wgslSource.Replace(
                    constMatch.Value,
                    $"const workgroup_size : vec3<u32> = vec3<u32>({x}u, {y}u, {z}u);");
            return wgslSource;
        }

        /// <summary>
        /// Compile an explicitly grouped kernel (the method a <c>LoadStreamKernel</c> / <c>LoadKernel</c> call takes) for launches with
        /// <paramref name="groupDim"/> threads per group, ahead of its first launch: the IL is compiled now (through the same kernel cache
        /// the loaders use, so the later load is a cache hit) and the browser builds the pipeline on a background thread
        /// (<c>createComputePipelineAsync</c>). Start several and await them together: the browser compiles them in parallel, where
        /// first launches compile one at a time with the GPU queue waiting. MEASURED in Chrome (4 distinct 50 KB shaders): 1571 ms
        /// first-launch compiles vs 511 ms async in parallel. Kernels with dynamic shared memory or specialized parameters are skipped.
        /// The kernel may be launched before the task has ended: the launch then waits for the rest of this build
        /// (<see cref="Backend.WebGPUBackend.DeferPipelineBuilds"/>, on by default). <see cref="BuildingPipelineCount"/> says how many are not ready.
        /// </summary>
        public Task PrecompileAsync(Delegate kernel, Index3D groupDim)
        {
            ArgumentNullException.ThrowIfNull(kernel);
            if (LoadBoxedLaunchKernel(kernel.Method, default, out _) is not WebGPUKernel k) return Task.CompletedTask;
            var compiled = k.CompiledKernel;
            if (compiled.HasDynamicSharedMemory) return Task.CompletedTask;
            var source = ResolveWorkgroupSource(compiled, groupDim.X, groupDim.Y, groupDim.Z);
            return NativeAccelerator.PrecompileComputeShaderAsync(source, "main", compiled.EntryPoint?.Name);
        }

        /// <summary>
        /// How many pipelines the browser is building in the background right now, for launches that wait for them and for
        /// <c>PrecompileAsync</c>. A page can show with it that a first visit prepares the graphics card. Always 0 with
        /// <see cref="Backend.WebGPUBackend.DeferPipelineBuilds"/> off.
        /// </summary>
        public int BuildingPipelineCount => NativeAccelerator.BuildingPipelineCount;

        /// <summary>
        /// <see cref="PrecompileAsync(Delegate, Index3D)"/> for an explicitly grouped kernel loaded with a specialization
        /// (<c>LoadStreamKernel(kernel, specialization)</c>): compiled through the same kernel cache under the same key as that load
        /// (a library's embedded shader is a hit, nothing is generated), and its pipeline built in the background. The shader is
        /// the one the load's dispatches use as is (a dispatch at the specialized group size does not rewrite it), so the first
        /// dispatch finds the pipeline ready. Call it for the kernels the app is about to run, e.g. the nodes of a model's graph.
        /// </summary>
        public Task PrecompileAsync(Delegate kernel, KernelSpecialization specialization)
        {
            ArgumentNullException.ThrowIfNull(kernel);
            if (LoadBoxedLaunchKernel(kernel.Method, specialization, out _) is not WebGPUKernel k) return Task.CompletedTask;
            var compiled = k.CompiledKernel;
            if (compiled.HasDynamicSharedMemory) return Task.CompletedTask;
            return NativeAccelerator.PrecompileComputeShaderAsync(compiled.WGSLSource, "main", compiled.EntryPoint?.Name);
        }

        /// <summary>
        /// Builds, in the background and in parallel (<c>createComputePipelineAsync</c>), the pipelines of the shaders imported from a
        /// previous visit (<see cref="PersistentShaderCache"/>, <see cref="ShaderArtifactSerializer.ImportCache"/>) for this device, so
        /// their first dispatches find a ready pipeline. A warm shader store saves the IL-to-WGSL translation but not the pipeline
        /// build, which a first dispatch otherwise does inside the GPU queue, one at a time (Tuvok / Lore, 2026-12-11: SD 1.5's first
        /// UNet call in Chrome on an RTX 2060 waited ~5.8 s on the GPU with every shader in a warm store, growing with each new
        /// kernel). Needs no kernel delegates: a stored shader is the WGSL its dispatch compiles.
        /// </summary>
        /// <param name="includeShadersUnusedLastVisit">False (default): only the shaders the previous visit used. True: every
        /// stored shader, including ones the app may no longer dispatch.</param>
        /// <param name="includeEmbedded">True: also every loaded library's embedded precompiled shaders for this device
        /// (<see cref="EmbeddedShaderBundles"/>), used by this app or not. False (default): a library ships all its kernels, and
        /// building them all costs a small app what it does not run (Tuvok, MobileNetV2: first visit 1.7 -> 2.8 s, return visit
        /// 170 -> 500 ms, 16 pipelines mostly unused). For a first visit, build the kernels the app is about to run with
        /// <see cref="PrecompileAsync(Delegate, KernelSpecialization)"/> instead; return visits get them from the store.</param>
        /// <returns>The number of pipelines requested (already cached or in progress included).</returns>
        /// <remarks>Skipped: shaders of other device profiles, shaders generated this session (built at their first dispatch),
        /// kernels with dynamic shared memory (their pipelines take dispatch-time override constants), and dispatches that patch
        /// the workgroup size of a kernel loaded without a matching <c>KernelSpecialization</c> (those request other WGSL).</remarks>
        public async Task<int> PrecompileStoredShadersAsync(bool includeShadersUnusedLastVisit = false, bool includeEmbedded = false)
        {
            var profileKey = Backend.ProfileForThisBackend().ToCacheKeyString();
            // the libraries' embedded shaders register on a kernel's first lookup; register them now so they are built too
            if (includeEmbedded) EmbeddedShaderBundles.RegisterLoaded(profileKey);
            // the embedded shaders the previous visit used (recorded by the store): their bundles registered, their pipelines built
            var embeddedUsedLastVisit = EmbeddedShaderBundles.RegisterLastVisitUses(profileKey, includeShadersUnusedLastVisit);
            var builds = new List<Task>();
            void Build(string source, IReadOnlyList<(int X, int Y, int Z)>? groupSizes, string? label)
            {
                builds.Add(NativeAccelerator.PrecompileComputeShaderAsync(source, "main", label));
                if (groupSizes is null || groupSizes.Count == 0) return;
                // the rewritten shaders the last visit dispatched (group sizes other than the compiled one)
                var compiled = WebGPUCompiledKernel.ParseCompiledWorkgroupSize(source);
                foreach (var (x, y, z) in groupSizes)
                {
                    var patched = ResolveWorkgroupSource(source, compiled, x, y, z, label);
                    if (!ReferenceEquals(patched, source)) builds.Add(NativeAccelerator.PrecompileComputeShaderAsync(patched, "main", label));
                }
            }
            foreach (var (kernelId, artifactProfile, specKey, artifact) in ShaderArtifactCache.Snapshot())
            {
                if (artifact.Backend != AcceleratorType.WebGPU || artifact.PackedSource is not { } text) continue;
                if (artifactProfile != profileKey) continue;   // another device
                if (artifact.SourceAssemblies is null && !artifact.Precompiled) continue;   // generated this session: built at its first dispatch
                embeddedUsedLastVisit.TryGetValue((kernelId, specKey), out var embeddedSizes);
                if (artifact.Embedded && !includeEmbedded && !embeddedUsedLastVisit.ContainsKey((kernelId, specKey))) continue;   // a library's whole kernel set: what the last visit used, or all on request
                if (!includeShadersUnusedLastVisit && artifact.UnusedVisits > 0) continue;
                if (artifact.CodegenMetadata is WebGPUBackend.WebGPUKernelMetadata meta && meta.DynamicSharedOverrides.Count > 0) continue;
                Build(text.Value, artifact.Embedded ? embeddedSizes : artifact.DispatchedGroupSizes, artifact.EntryPointName);
            }
            await Task.WhenAll(builds);
            return builds.Count;
        }

        /// <summary>
        /// <see cref="PrecompileAsync(Delegate, Index3D)"/> for an implicitly grouped kernel loaded with <c>LoadAutoGroupedStreamKernel</c>.
        /// </summary>
        public Task PrecompileAutoGroupedAsync(Delegate kernel)
        {
            ArgumentNullException.ThrowIfNull(kernel);
            return PrecompileAutoGroupedAsync(kernel.Method);
        }

        private Task PrecompileAutoGroupedAsync(MethodInfo method)
        {
            if (LoadBoxedLaunchAutoGroupedKernel(method, out _) is not WebGPUKernel k) return Task.CompletedTask;
            var compiled = k.CompiledKernel;
            if (compiled.HasDynamicSharedMemory) return Task.CompletedTask;
            return NativeAccelerator.PrecompileComputeShaderAsync(compiled.WGSLSource, "main", compiled.EntryPoint?.Name);
        }

        /// <inheritdoc/>
        protected override Task BeforeKernelCompileAsync() => BrowserYield.ToEventLoopAsync();

        /// <inheritdoc/>
        /// <remarks>The kernel is already compiled and cached by the loader, so this is a cache hit plus the async pipeline.</remarks>
        protected override Task AfterAutoGroupedKernelLoadAsync(MethodInfo method) => PrecompileAutoGroupedAsync(method);

        /// <summary>
        /// Gets the native WebGPU accelerator for low-level GPU access.
        /// </summary>
        public WebGPUNativeAccelerator NativeAccelerator { get; private set; } = null!;

        /// <summary>
        /// Gets the WebGPU backend used for kernel compilation.
        /// </summary>
        public WebGPUBackend Backend { get; private set; } = null!;

        /// <summary>
        /// Effective F64 emulation mode for kernels compiled on this accelerator. Reads
        /// from / writes to the underlying <see cref="WebGPUBackend.F64Mode"/>. Use this
        /// to flip between Dekker (fast, ~48-53 bit), Ozaki (strict IEEE 754), and
        /// Disabled (f32 promotion) without recreating the accelerator. Kernels compiled
        /// before the flip retain their original mode in cache; new compilations pick up
        /// the change. See <see cref="AcceleratorRequirements.RequiresFloat64Strict"/>
        /// for the consumer-facing path that auto-promotes to Ozaki.
        /// </summary>
        public F64EmulationMode F64Mode
        {
            get => Backend.F64Mode;
            set => Backend.F64Mode = value;
        }

        /// <summary>
        /// Gets the set of WebGPU features enabled on this device.
        /// </summary>
        public HashSet<string> EnabledFeatures => NativeAccelerator?.EnabledFeatures ?? new HashSet<string>();

        /// <inheritdoc/>
        public override int MaxStorageBufferBindings =>
            NativeAccelerator?.MaxStorageBuffersPerShaderStage ?? 10;

        /// <summary>
        /// WebGPU requires storage buffer binding offsets to be aligned to this value.
        /// Spec default: 256 bytes. Query from device.limits.minStorageBufferOffsetAlignment.
        /// </summary>
        private const ulong MinStorageBufferOffsetAlignment = 256UL;

        private static readonly ConcurrentDictionary<Type, int> _bitsPerElementCache = new();

        /// <summary>
        /// Bits one element of the view occupies in its buffer: 4 for a [PackedBits(4)] type, else its
        /// size * 8 (the view's element type is its <c>ArrayView&lt;T&gt;</c> argument).
        /// </summary>
        private static int BitsPerElementOf(IContiguousArrayView view) =>
            // Static factory + argument: a lambda capturing `view` allocated a closure on EVERY call, hit or miss
            // (MEASURED 2026-10-02, AOT CPU profile: ~0.2 ms a frame of DAv3 168x98).
            _bitsPerElementCache.GetOrAdd(view.GetType(), static (t, v) =>
            {
                var elem = t.IsGenericType ? t.GetGenericArguments()[0] : null;
                return elem != null && Attribute.GetCustomAttribute(elem, typeof(PackedBitsAttribute)) is PackedBitsAttribute pb && pb.Bits > 0
                    ? pb.Bits
                    : v.ElementSize * 8;
            }, view);

        /// <summary>Keeps what the launch code worked out for a launch without struct arguments (see <see cref="WebGPUArgumentLayout"/>).</summary>
        private static WebGPUArgumentLayout BuildArgumentLayout(WebGPUAccelerator accelerator, WebGPUCompiledKernel kernel, object[] args,
            Dictionary<int, ScalarPackingEntry> packedScalars, int[] argsToEffectiveOffset, int skippedArgs)
        {
            var oneD = new Func<object, IContiguousArrayView>?[args.Length];
            for (int i = 0; i < args.Length; i++) oneD[i] = args[i] is { } a ? GetOneDViewAccessor(a.GetType()) : null;
            return new WebGPUArgumentLayout(args, packedScalars, argsToEffectiveOffset, oneD)
            {
                Direct = WebGPUDirectLaunch.TryCreate(kernel, args, packedScalars, skippedArgs, accelerator.MaxStorageBufferBindings,
                    WebGPUStream.ArenaSlotBytes, accelerator.Backend.EnableF64Emulation,
                    static view => GetOneDViewAccessor(view.GetType()) is { } baseView ? BitsPerElementOf(baseView(view)) : null),
            };
        }

        private static ulong Gcd(ulong a, ulong b) { while (b != 0) (a, b) = (b, a % b); return a; }

        /// <summary>
        /// True if the underlying GPU device has been lost (driver crash, GPU reset, etc.).
        /// </summary>
        public bool IsDeviceLost => NativeAccelerator?.IsDeviceLost ?? false;

        /// <summary>
        /// Fired when the GPU device is lost. Parameters are (reason, message).
        /// </summary>
        public event Action<string, string>? DeviceLost;

        /// <summary>
        /// Method info for the static RunKernel method used by kernel launchers.
        /// </summary>
        public static readonly MethodInfo RunKernelMethod = typeof(WebGPUAccelerator).GetMethod(
            nameof(RunKernel),
            BindingFlags.Public | BindingFlags.Static)!;

        #region Caching Infrastructure

        // Reflection cache: caches PropertyInfo/FieldInfo for dimension extraction per type
        private static readonly ConcurrentDictionary<Type, ReflectionMetadataCache> _reflectionCache = new();

        // 🔴 THE SCALAR POOL IS PER-DEVICE, AND THAT IS NOT OPTIONAL. It used to be one flat
        // [ThreadStatic] list with the comment "per-device pools would require instance field" - which
        // made every buffer in it reachable from ANY accelerator. Rent one on a second device and
        // Dawn rejects the bind group outright:
        //
        //   [Buffer "PooledScalar"] is associated with [Device], and cannot be used with [Device].
        //
        // Any app or test run that creates more than one WebGPU accelerator hits it, which is why
        // EnableBufferPooling had to ship disabled. Keyed on the GPUDevice wrapper instance (one per
        // accelerator) so a device's pool dies with the device rather than outliving it.
        [ThreadStatic]
        private static Dictionary<GPUDevice, List<GPUBuffer>>? _scalarBufferPools;

        private static List<GPUBuffer> PoolFor(GPUDevice device)
        {
            _scalarBufferPools ??= new Dictionary<GPUDevice, List<GPUBuffer>>();
            if (!_scalarBufferPools.TryGetValue(device, out var pool))
                _scalarBufferPools[device] = pool = new List<GPUBuffer>();
            return pool;
        }

        // Reusable lists to avoid per-dispatch allocations
        [ThreadStatic]
        private static List<GPUBuffer>? _reusableScalarReturnList;
        [ThreadStatic]
        private static List<GPUBindGroupEntry>? _reusableEntryList;
        [ThreadStatic]
        private static List<object?>? _reusableExpandedArgs;
        [ThreadStatic]
        private static HashSet<int>? _reusableBodyStructScalarSet;
        [ThreadStatic]
        private static Dictionary<int, ScalarPackingEntry>? _reusablePackedScalarLookup;
        [ThreadStatic]
        private static BindingIntMap? _reusableViewElementOffsets;
        [ThreadStatic]
        private static BindingIntMap? _reusableViewElementCounts;
        [ThreadStatic]
        private static GPUBuffer?[]? _reusableBoundBuffers;

        /// <summary>
        /// Values by small integer key (a binding index, or -(parameter index + 1)): two arrays instead of a hash table, for the
        /// per-view values every launch writes and reads back. <see cref="Clear"/> is O(1): an entry counts only with the current stamp.
        /// </summary>
        private sealed class BindingIntMap
        {
            private int[] _values = new int[32];
            private int[] _stamps = new int[32];
            private int _stamp = 1;

            private static int Slot(int key) => key >= 0 ? key << 1 : (-key << 1) - 1;

            public void Clear()
            {
                if (++_stamp != int.MaxValue) return;
                Array.Clear(_stamps);
                _stamp = 1;
            }

            public int this[int key]
            {
                set
                {
                    int slot = Slot(key);
                    if (slot >= _values.Length)
                    {
                        int size = Math.Max(slot + 1, _values.Length * 2);
                        Array.Resize(ref _values, size);
                        Array.Resize(ref _stamps, size);
                    }
                    _values[slot] = value;
                    _stamps[slot] = _stamp;
                }
            }

            public bool TryGetValue(int key, out int value)
            {
                int slot = Slot(key);
                if (slot < _values.Length && _stamps[slot] == _stamp) { value = _values[slot]; return true; }
                value = 0;
                return false;
            }
        }

        #endregion

        #region Bind-Group Cache (opt-in: WebGPUBackend.EnableBindGroupCaching)

        // For fixed-shape workloads (e.g. ML fixed-shape decode) the same kernels re-dispatch over
        // the same buffers every step. Recreating + disposing a GPUBindGroup per dispatch is the
        // dominant per-step GPU cost (the browser revalidates each freshly-created bind group).
        // This cache keys on the (pipeline + data-buffer bindings) signature and reuses the
        // GPUBindGroup across dispatches. The per-dispatch scalar/lock params buffers have
        // non-stable identity (freshly allocated, or pooled LIFO), so a cached entry OWNS a stable
        // scalar/lock buffer set and rewrites their contents on each hit. Correctness is inherent:
        // a bind group binds BUFFERS, not their contents. Default OFF; cleared via
        // ClearBindGroupCache(). Per-accelerator instance state (bind groups are device-specific);
        // WebGPU runs only in the single-threaded browser, so no locking is required.
        private readonly Dictionary<BindGroupCacheKey, BindGroupCacheEntry> _bindGroupCache = new();

        // Recur-only eviction: a signature is cached only on its SECOND sighting. Keys seen exactly
        // once live here (cheap - no GPU resources) until they recur or the cache is cleared, so
        // single-use dispatches never accumulate live GPUBindGroups. This bounds the cache to
        // genuinely-reused signatures and is the guard against the unbounded-growth / WebGPU
        // framework-error UI seen when a low-hit-rate workload cached every one-shot dispatch.
        private readonly HashSet<BindGroupCacheKey> _bindGroupSeen = new();

        private long _bindGroupCacheHits;
        private long _bindGroupCacheMisses;

        /// <summary>Bind-group cache hits since the last clear. Diagnostic / perf telemetry.</summary>
        public long BindGroupCacheHits => _bindGroupCacheHits;

        /// <summary>Bind-group cache misses since the last clear. Diagnostic / perf telemetry.</summary>
        public long BindGroupCacheMisses => _bindGroupCacheMisses;

        /// <summary>
        /// Number of bind groups currently held in the cache. Under recur-only eviction this stays
        /// bounded to genuinely-reused signatures (a one-shot dispatch is recorded in the seen-set but
        /// never cached), so it stays ~0 for a workload with no repeated (pipeline + buffer-binding)
        /// signatures - the guard against unbounded growth.
        /// </summary>
        public int BindGroupCacheEntryCount => _bindGroupCache.Count;

        private bool? _isNvidiaAdapter;
        /// <summary>
        /// True when the GPU behind this accelerator is NVIDIA: the device's <c>adapterInfo.vendor</c> (which also covers
        /// a device handed in by another library), else the adapter's vendor read at device creation. False when neither
        /// is available. Gates <see cref="WebGPUBackend.NvidiaLargeFunctionArrayFlush"/>.
        /// </summary>
        public bool IsNvidiaAdapter => _isNvidiaAdapter ??= DetectNvidiaAdapter();

        private bool DetectNvidiaAdapter()
        {
            string? vendor = null;
            try
            {
                using var info = NativeAccelerator?.NativeDevice?.AdapterInfo;
                vendor = info?.Vendor;
            }
            catch { /* GPUDevice.adapterInfo is newer than WebGPU itself; fall back to the adapter read at creation */ }
            if (string.IsNullOrWhiteSpace(vendor) && Device is WebGPUILGPUDevice ilgpuDevice)
            {
                try { vendor = ilgpuDevice.NativeDevice?.Vendor; } catch { }
            }
            return vendor != null && vendor.Contains("nvidia", StringComparison.OrdinalIgnoreCase);
        }

        /// <summary>
        /// Number of times this accelerator's stream submitted its pending work (each <c>FlushPending</c> that had
        /// anything to submit). A diagnostic: tests use it to see where batch boundaries fall.
        /// </summary>
        public long StreamSubmitCount { get; private set; }

        /// <summary>
        /// Number of submits made by the NVIDIA large-function-array workaround
        /// (<see cref="WebGPUBackend.NvidiaLargeFunctionArrayFlush"/>, https://github.com/LostBeard/SpawnDev.ILGPU/issues/10).
        /// </summary>
        public long LargeFunctionArrayFlushCount { get; private set; }

        /// <summary>Called by the stream immediately after a Submit: every recorded dispatch is now on the
        /// queue, so no cached entry's scalar buffer can still be referenced by unexecuted work and each
        /// becomes rewritable again. Cheap - the cache is small and this runs once per flush, not per
        /// dispatch. See <c>BindGroupCacheEntry.UsedSinceFlush</c> for why it exists.</summary>
        internal void MarkBindGroupCacheFlushed()
        {
            // Entries retired by a mid-batch ClearBindGroupCache are safe to free now: the Submit that just
            // happened handed every dispatch referencing them to the queue.
            if (_retiredBindGroupEntries.Count > 0)
            {
                foreach (var entry in _retiredBindGroupEntries)
                    entry.DisposeResources();
                _retiredBindGroupEntries.Clear();
            }

            if (_bindGroupCache.Count == 0) return;
            foreach (var entry in _bindGroupCache.Values)
                entry.UsedSinceFlush = false;
        }

        /// <summary>
        /// One binding slot in a cached bind group's signature: which slot, which buffer (by the
        /// REFERENCE IDENTITY of its backing memory-buffer object), and the bound sub-range.
        /// Compared by reference-equality on the buffer object so two dispatches over the SAME
        /// buffer instances (the fixed-shape decode loop reuses buffer instances across steps)
        /// produce the same key, while DIFFERENT buffers never collide.
        ///
        /// NOTE: <see cref="global::ILGPU.Runtime.MemoryBuffer.NativePtr"/> is deliberately NOT
        /// used here - WebGPU device buffers have no native CPU pointer, so NativePtr is not
        /// unique per buffer and keying on it caused different buffers to false-hit the cache and
        /// bind the wrong GPU memory (caught by BindGroupCache_DifferentBuffersMiss). Object
        /// identity is unique per buffer AND stable across decode-step reuse.
        /// </summary>
        private readonly struct BindGroupBinding : IEquatable<BindGroupBinding>
        {
            public readonly uint Binding;
            public readonly object Buffer;
            public readonly ulong Offset;
            public readonly ulong Size;

            public BindGroupBinding(uint binding, object buffer, ulong offset, ulong size)
            {
                Binding = binding;
                Buffer = buffer;
                Offset = offset;
                Size = size;
            }

            public bool Equals(BindGroupBinding other) =>
                Binding == other.Binding && ReferenceEquals(Buffer, other.Buffer) &&
                Offset == other.Offset && Size == other.Size;

            public override bool Equals(object? obj) => obj is BindGroupBinding b && Equals(b);

            public override int GetHashCode() =>
                System.HashCode.Combine(
                    Binding,
                    System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(Buffer),
                    Offset, Size);
        }

        /// <summary>
        /// Cache key for a reusable bind group: the compiled shader/pipeline identity plus the
        /// ordered DATA-buffer bindings. The owned scalar/lock buffers are deliberately excluded
        /// from the key (they have stable identity per entry), so only data-buffer identity,
        /// offset, or size variation forces a rebuild.
        /// </summary>
        private readonly struct BindGroupCacheKey : IEquatable<BindGroupCacheKey>
        {
            public readonly object Pipeline;          // WebGPUComputeShader instance (stable via shader cache)
            public readonly BindGroupBinding[] Bindings;

            public BindGroupCacheKey(object pipeline, BindGroupBinding[] bindings)
            {
                Pipeline = pipeline;
                Bindings = bindings;
            }

            public bool Equals(BindGroupCacheKey other)
            {
                if (!ReferenceEquals(Pipeline, other.Pipeline)) return false;
                if (Bindings.Length != other.Bindings.Length) return false;
                for (int i = 0; i < Bindings.Length; i++)
                    if (!Bindings[i].Equals(other.Bindings[i])) return false;
                return true;
            }

            public override bool Equals(object? obj) => obj is BindGroupCacheKey k && Equals(k);

            public override int GetHashCode()
            {
                var hc = new System.HashCode();
                hc.Add(System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(Pipeline));
                for (int i = 0; i < Bindings.Length; i++) hc.Add(Bindings[i]);
                return hc.ToHashCode();
            }
        }

        /// <summary>
        /// A cached bind group plus the stable scalar/lock buffers it owns. The bind group binds
        /// these owned buffers; their contents are rewritten on each cache hit (a bind group
        /// references buffers, not their contents). Released when the cache is cleared.
        /// </summary>
        private sealed class BindGroupCacheEntry
        {
            public GPUBindGroup BindGroup = null!;
            public GPUBuffer? ScalarBuffer;          // cache-owned _scalar_params (256B)
            public List<GPUBuffer>? LockBuffers;     // cache-owned i64-spinlock buffers (256B each), zeroed per hit

            // 🔴 THE TWO FIELDS THAT MAKE REWRITING THE SCALAR BUFFER SAFE.
            //
            // A bind group binds BUFFERS, not their contents, so the original design rewrote this entry's
            // 256B scalar buffer on every hit. That is only correct when the previous dispatch has already
            // been SUBMITTED. queue.writeBuffer executes in queue order at CALL time, while a dispatch sits
            // in the command encoder until submit() - so for two batched dispatches sharing this entry the
            // real order is writeBuffer(#1), writeBuffer(#2), submit(#1,#2) and BOTH read #2's scalars.
            //
            // The cache's own tests never caught it because every one of them synchronizes between
            // dispatches ("mirrors the fixed-shape decode loop's per-step Synchronize"). A GRAPH does not:
            // SpawnDev.ILGPU.ML runs Kokoro as 1,850 nodes with three drains. Enabling the cache there gave
            // "[WebGPU] 330 GPU error(s) during dispatch" - a corrupted scalar is frequently a COUNT, and a
            // wrong count is an out-of-bounds access rather than merely a wrong number.
            //
            // ScalarBytes  = what is currently IN ScalarBuffer, so an identical-scalar hit can skip the
            //                write entirely (always safe, and the common case for a fixed-shape graph).
            // UsedSinceFlush = a dispatch has referenced this entry since the last submit, so the buffer
            //                may be read by work that has not run yet and MUST NOT be rewritten.
            public byte[]? ScalarBytes;
            public bool UsedSinceFlush;

            public void DisposeResources()
            {
                try { BindGroup?.Dispose(); } catch { }
                if (ScalarBuffer != null)
                {
                    ScalarDestroyedByCacheEntry++;
                    try { ScalarBuffer.Destroy(); ScalarBuffer.Dispose(); } catch { }
                }
                if (LockBuffers != null)
                {
                    foreach (var b in LockBuffers)
                    {
                        try { b.Destroy(); b.Dispose(); } catch { }
                    }
                }
            }
        }

        /// <summary>
        /// Releases every cached <see cref="GPUBindGroup"/> and the stable scalar/lock buffers
        /// those entries own, and resets the hit/miss counters. Call when the buffer set backing
        /// the cached dispatches changes (e.g. fixed-shape generation teardown), AFTER a
        /// <c>Synchronize</c> so no batch is in flight referencing a cached group. No-op when the
        /// cache is empty (bind-group caching never enabled).
        /// </summary>
        public void ClearBindGroupCache()
        {
            // 🔴 RETIRE, DO NOT DISPOSE, WHILE A BATCH IS OPEN.
            //
            // This used to destroy every entry's scalar/lock buffers immediately. That is correct only under
            // the contract in the summary above - "AFTER a Synchronize" - and ONE caller does not honour it:
            // OnShaderEvicting. A shader eviction happens mid-run, driven by cache pressure, with dispatches
            // already recorded into the open command encoder. Destroying the buffers those dispatches bind
            // makes the NEXT submit fail, and Dawn reports it against the buffer rather than the eviction:
            //
            //     [Buffer "PooledScalar"] used in submit while destroyed.
            //      - While calling [Queue].Submit([[CommandBuffer]])
            //
            // MEASURED 2026-09-15: 330 of those in one Kokoro pass with the cache enabled (1,850 nodes,
            // three drains, so hundreds of dispatches per encoder), surfacing as a failure at node 1238
            // 'ReduceSum' - a node with nothing wrong with it. That is why bind-group caching shipped
            // opt-in and off, and why bind-group creation is still the largest WebGPU dispatch phase.
            //
            // So: if nothing is batched, free now; otherwise hand the entries to the retired list and let
            // the next flush free them AFTER its Submit. Same shape as the retired-plan lists elsewhere in
            // the stack - a captured/batched plan's resources outlive the object that owned them.
            if (HasPendingBatch)
            {
                foreach (var entry in _bindGroupCache.Values)
                    _retiredBindGroupEntries.Add(entry);
            }
            else
            {
                foreach (var entry in _bindGroupCache.Values)
                    entry.DisposeResources();
            }
            _bindGroupCache.Clear();
            _bindGroupSeen.Clear();
            _bindGroupCacheHits = 0;
            _bindGroupCacheMisses = 0;
        }

        /// <summary>Entries pulled out of the cache while a command batch was still open. Their GPU
        /// resources are referenced by recorded-but-unsubmitted dispatches, so they are freed after the
        /// next Submit instead of immediately. See <see cref="ClearBindGroupCache"/>.</summary>
        private readonly List<BindGroupCacheEntry> _retiredBindGroupEntries = new();

        /// <summary>True when the default stream holds a command encoder with recorded work that has not
        /// been submitted yet - i.e. destroying a GPU resource it references would be a use-after-free.</summary>
        private bool HasPendingBatch => HasPendingWorkAny;

        /// <summary>
        /// The streams that have recorded something since their last submit, in the order of their first record: the default stream and those of
        /// <see cref="Accelerator.CreateStream()"/>. Until 5.4.98 only the default stream was submitted before a buffer was read, written by the host or disposed.
        /// </summary>
        private readonly List<WebGPUStream> _streamsWithWork = new();

        /// <summary>True while plain-dispatch records (which name buffers by id) wait for submission.</summary>
        internal bool HasPendingRecordBatch
        {
            get
            {
                foreach (var stream in _streamsWithWork)
                    if (stream.HasBatch) return true;
                return false;
            }
        }

        /// <summary>True while ANY recorded-but-unsubmitted work exists (record batch or open command encoder).</summary>
        internal bool HasPendingWorkAny
        {
            get
            {
                foreach (var stream in _streamsWithWork)
                    if (stream.HasPendingWork) return true;
                return false;
            }
        }

        #endregion

        #region Shader-Resolution Cache (WebGPUBackend.EnableShaderResolveCache, default ON)

        // Caches the resolved compute shader per (compiled-kernel identity + dispatch-config signature) so
        // a re-dispatch of the same kernel at the same config skips GetOrCreateComputeShader — and its
        // O(WGSL-length) shader-cache content HASH — every dispatch. The shader resolution is a pure
        // function of (compiled kernel, dispatch config); the key below captures EVERY config input that
        // feeds it (see BuildShaderResolveKey), with the compiled-kernel identity capturing everything else
        // (WGSL, entry point, dynamic-shared overrides, IsExplicitlyGrouped). So a hit returns the exact
        // shader the resolve would have produced — complete by construction, no wrong-shader risk. The cache
        // holds REFERENCES to shaders owned by the native accelerator's _shaderCache, so it adds no GPU
        // resources and needs no eviction. Per-accelerator (shaders are device-specific).
        //
        // WEAK in the compiled kernel (5.4.45): keyed by the compiled kernel through a ConditionalWeakTable, so this
        // speed cache never decides how long a kernel lives. It was a Dictionary keyed by the compiled kernel object,
        // which held every kernel ever dispatched for the accelerator's whole life: on WebGPU a kernel outlived its
        // owner, unlike every other backend (ILGPU's kernel cache is weak by design), and a kernel that came back
        // through a path outside the accelerator's compiled-kernel cache (a SpecializedValue kernel after its owner
        // was collected) was compiled again while the old copy stayed held - one more dead kernel per reload
        // (measured 2026-11-22, the kernel-lifetime diagnostic; ML saw 18 of an LLM's 44 kernels survive a GC).
        private readonly System.Runtime.CompilerServices.ConditionalWeakTable<WebGPUCompiledKernel, Dictionary<ShaderResolveKey, WebGPUComputeShader>> _shaderResolveCache = new();
        private long _shaderResolveCacheHits;
        // Counts every removal from the cache. A kernel remembers the shader of its last launch (WebGPUKernel.LastShader), which skips
        // both table lookups for the usual relaunch with the same configuration; it is only used while this number is unchanged.
        private int _shaderResolveEpoch = 1;
        private long _argumentLayoutReuses;
        /// <summary>Launches that reused their kernel's argument layout (<see cref="WebGPUBackend.ReuseArgumentLayout"/>).</summary>
        public long ArgumentLayoutReuses => _argumentLayoutReuses;
        private long _directLaunches, _directLaunchChecks;
        /// <summary>Launches written straight from their arguments (<see cref="WebGPUBackend.DirectLaunch"/>).</summary>
        public long DirectLaunches => _directLaunches;
        /// <summary>Launches whose direct form was compared with the general one (<see cref="WebGPUBackend.VerifyScalarPacking"/>).</summary>
        public long DirectLaunchChecks => _directLaunchChecks;
        private long _shaderResolveCacheMisses;

        /// <summary>Number of dispatches that reused a cached resolved shader (skipped GetOrCreateComputeShader + its O(WGSL) hash).</summary>
        public long ShaderResolveCacheHits => _shaderResolveCacheHits;

        /// <summary>Number of dispatches that resolved + cached a shader (first sight of a (kernel, config)).</summary>
        public long ShaderResolveCacheMisses => _shaderResolveCacheMisses;

        // Identity of a shader resolution WITHIN one compiled kernel (the outer table is keyed by the kernel, which
        // fixes the WGSL, entry point, dynamic-shared overrides and IsExplicitlyGrouped): the dispatch-config inputs
        // that change the resolved shader - the explicit GroupDim (drives the @workgroup_size patch) and the
        // dynamic-shared-memory element count/size. Value equality on the config fields.
        internal readonly struct ShaderResolveKey : IEquatable<ShaderResolveKey>
        {
            public readonly uint UserDim;
            public readonly int GroupX, GroupY, GroupZ, SmNumElements, SmElementSize;
            /// <summary>The variant for a launch with one buffer behind several parameters (<see cref="WebGPUBindingAliases"/>), else null.</summary>
            public readonly string? Aliases;

            public ShaderResolveKey(uint userDim, int gx, int gy, int gz, int smNum, int smElem, string? aliases = null)
            {
                Aliases = aliases;
                UserDim = userDim;
                GroupX = gx; GroupY = gy; GroupZ = gz;
                SmNumElements = smNum; SmElementSize = smElem;
            }

            public bool Equals(ShaderResolveKey o) =>
                UserDim == o.UserDim &&
                GroupX == o.GroupX && GroupY == o.GroupY && GroupZ == o.GroupZ &&
                SmNumElements == o.SmNumElements && SmElementSize == o.SmElementSize && Aliases == o.Aliases;

            public ShaderResolveKey WithAliases(string aliases) => new(UserDim, GroupX, GroupY, GroupZ, SmNumElements, SmElementSize, aliases);

            public override bool Equals(object? obj) => obj is ShaderResolveKey k && Equals(k);

            public override int GetHashCode() => System.HashCode.Combine(
                UserDim, GroupX, GroupY, GroupZ, SmNumElements, SmElementSize, Aliases);
        }

        // Builds the resolution key from (compiled kernel, dispatch dimension). MUST mirror RunKernel's
        // resolution inputs EXACTLY: the KernelConfig
        // GroupDim (workgroup patch), and the dynamic-shared element count/size. Keep in lock-step with the
        // "Build override constants" + workgroup-patch blocks in RunKernel.
        private static ShaderResolveKey BuildShaderResolveKey(WebGPUCompiledKernel ck, object dimension)
        {
            // The user dimension is NOT a resolution input any more: it is a packed scalar
            // (ScalarPackingEntry.IsUserDim), not a pipeline override, so one resolved shader serves every
            // dispatch size. Keying on it would still mint an entry per size.
            const uint userDim = 0;
            int gx = 0, gy = 0, gz = 0, smNum = 0, smElem = 0;
            if (dimension is KernelConfig kc)
            {
                gx = kc.GroupDim.X; gy = kc.GroupDim.Y; gz = kc.GroupDim.Z;
                if (ck.HasDynamicSharedMemory && kc.UsesDynamicSharedMemory)
                {
                    var smc = kc.SharedMemoryConfig;
                    smNum = smc.NumElements;
                    smElem = smc.ElementSize;
                }
            }
            return new ShaderResolveKey(userDim, gx, gy, gz, smNum, smElem);
        }

        /// <summary>
        /// Clears the per-(kernel, config) shader-resolution cache and resets its hit/miss counters. The
        /// cache only holds references to shaders owned by the native accelerator's shader cache, so this
        /// frees no GPU resources — it just drops the fast-path lookup (e.g. for a test's clean slate).
        /// </summary>
        public void ClearShaderResolveCache()
        {
            _shaderResolveEpoch++;
            _shaderResolveCache.Clear();
            _shaderResolveCacheHits = 0;
            _shaderResolveCacheMisses = 0;
        }

        /// <summary>
        /// Drops every reference this accelerator holds to <paramref name="shader"/>. Called by the native
        /// accelerator immediately BEFORE it disposes an evicted/cleared shader.
        /// <para>
        /// This cache stores raw references to shaders OWNED by the native accelerator's shader cache, so an
        /// eviction that did not purge here would leave an entry pointing at a disposed shader and return a
        /// released pipeline on its next hit - a use-after-dispose that would surface as an opaque WebGPU
        /// error far from the cause. The bind-group cache is cleared wholesale rather than filtered: its key
        /// is built from buffer identity, not shader identity, so entries cannot be mapped back to the
        /// evicted shader, and rebuilding a bind group is cheap next to the correctness risk.
        /// </para>
        /// </summary>
        private void OnShaderEvicting(WebGPUComputeShader shader)
        {
            _shaderResolveEpoch++;   // kernels forget the shader of their last launch (WebGPUKernel.LastShader)
            // A record batch names this shader's pipeline and layout by SpawnJS id and only resolves them at
            // submit; the legacy encoder captured the JS objects when the pass was encoded. Submit first, so the
            // Dispose that follows this callback cannot release a pipeline a recorded dispatch still needs.
            if (HasPendingRecordBatch) FlushPendingCommands();
            List<ShaderResolveKey>? stale = null;
            foreach (var perKernel in _shaderResolveCache)
            {
                stale?.Clear();
                foreach (var kv in perKernel.Value)
                {
                    if (ReferenceEquals(kv.Value, shader)) (stale ??= new()).Add(kv.Key);
                }
                if (stale != null)
                    foreach (var key in stale) perKernel.Value.Remove(key);
            }

            if (_bindGroupCache.Count > 0) ClearBindGroupCache();
        }

        /// <summary>
        /// Releases all compiled-shader resources cached by this accelerator - the GPUShaderModule /
        /// GPUComputePipeline / GPUBindGroupLayout triple per distinct kernel, plus the dispatch-path
        /// resolution and bind-group caches that reference them - WITHOUT disposing the accelerator.
        /// <para>
        /// The shader cache is otherwise bound to the accelerator's lifetime, so a long-lived accelerator that
        /// keeps compiling new kernels (a test class running hundreds of one-off kernels, or a workload that
        /// specialises kernels per shape) holds every pipeline it ever built. Call this to reclaim that between
        /// phases. Subsequent dispatches simply recompile on demand.
        /// </para>
        /// </summary>
        public void ClearShaderCache()
        {
            ClearShaderResolveCache();
            ClearBindGroupCache();
            NativeAccelerator?.ClearShaderCache();
        }

        /// <summary>Number of compiled shaders currently retained by this accelerator (see <see cref="ClearShaderCache"/>).</summary>
        public int CachedShaderCount => NativeAccelerator?.CachedShaderCount ?? 0;

        #endregion

        #region Dispatch Log

        /// <summary>
        /// Record of a single kernel dispatch for post-mortem debugging.
        /// </summary>
        public record DispatchRecord(
            string KernelName,
            int WorkgroupSize,
            uint GridDimX, uint GridDimY, uint GridDimZ,
            int BindingCount,
            bool WorkgroupSizePatched,
            DateTime Timestamp);

        // One slot per launch, overwritten in place: a launch writes numbers and references, no object. The clock is a call out of
        // WebAssembly, so the launches of one batch share the time the batch began.
        private struct LoggedDispatch { public string Kernel; public int GroupSize, Bindings; public uint X, Y, Z; public bool Patched; public DateTime Time; }
        private static LoggedDispatch[] _dispatchLog = new LoggedDispatch[100];
        private static int _dispatchLogNext, _dispatchLogCount;
        private static DateTime _dispatchLogTime;

        /// <summary>
        /// The most recent kernel dispatches, oldest first. Inspect after test failures
        /// to see exact parameters for each launch. <see cref="DispatchRecord.Timestamp"/> is when the launch's batch began.
        /// </summary>
        public static IReadOnlyCollection<DispatchRecord> DispatchLog
        {
            get
            {
                var records = new DispatchRecord[_dispatchLogCount];
                for (int i = 0; i < records.Length; i++)
                {
                    ref var d = ref _dispatchLog[(_dispatchLogNext - records.Length + i + _dispatchLog.Length) % _dispatchLog.Length];
                    records[i] = new DispatchRecord(d.Kernel, d.GroupSize, d.X, d.Y, d.Z, d.Bindings, d.Patched, d.Time);
                }
                return records;
            }
        }

        /// <summary>
        /// Maximum number of dispatch records to retain. Changing it empties the log; 0 turns it off.
        /// </summary>
        public static int MaxDispatchLogSize
        {
            get => _dispatchLog.Length;
            set { _dispatchLog = new LoggedDispatch[value]; _dispatchLogNext = _dispatchLogCount = 0; }
        }

        #endregion

        // Cache for CopyStructToBytes<T> MethodInfo per type (avoids repeated MakeGenericMethod)
        private static readonly ConcurrentDictionary<Type, MethodInfo> _copyStructMethodCache = new();

        /// <summary>
        /// Copies the raw bytes of a value-type struct into the destination byte array.
        /// Uses MemoryMarshal.AsBytes to reinterpret the struct as bytes — no GCHandle pinning required.
        /// This works for all value types including closed generic structs.
        /// </summary>
        private static void CopyStructToBytes<T>(T value, byte[] dest) where T : struct
        {
            var span = System.Runtime.InteropServices.MemoryMarshal.AsBytes(
                System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(ref value, 1));
            span.CopyTo(dest);
        }

        [UnconditionalSuppressMessage("Trimming", "IL2071", Justification = "CopyStructToBytes<T> is constrained to struct, which implies a parameterless-constructor requirement; every value type satisfies it and the method never constructs T - it reinterprets the value as bytes.")]
        private static MethodInfo GetCopyStructMethod(Type type)
        {
            return _copyStructMethodCache.GetOrAdd(type, t =>
                typeof(WebGPUAccelerator)
                    .GetMethod(nameof(CopyStructToBytes), BindingFlags.NonPublic | BindingFlags.Static)!
                    .MakeGenericMethod(t));
        }

        /// <summary>
        /// Checks if a value-type struct contains any pointer-like fields (IntPtr, UIntPtr, or pointer types)
        /// at any nesting level. Such structs cannot be safely copied with MemoryMarshal.AsBytes in Blazor WASM
        /// and must be decomposed into their constituent fields.
        /// This catches IGridStrideKernelBody implementations like InitializerImplementation and
        /// ReductionImplementation which contain ArrayView fields (which internally hold an IntPtr).
        /// </summary>
        private static readonly ConcurrentDictionary<Type, bool> _containsPointerCache = new();
        [UnconditionalSuppressMessage("Trimming", "IL2070", Justification = global::ILGPU.Util.TrimmingAnnotations.StructureLayout)]
        private static bool ContainsPointerFields(Type type)
        {
            if (!type.IsValueType || type.IsPrimitive) return false;
            if (type == typeof(IntPtr) || type == typeof(UIntPtr)) return true;
            return _containsPointerCache.GetOrAdd(type, t =>
            {
                var flags = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
                foreach (var field in t.GetFields(flags))
                {
                    var ft = field.FieldType;
                    // MemoryMarshal.AsBytes fails for structs containing:
                    // 1. Raw pointer types (T*)
                    // 2. IntPtr / UIntPtr
                    // 3. Reference types (class instances, e.g. MemoryBuffer inside ArrayView<T>)
                    if (ft.IsPointer || ft == typeof(IntPtr) || ft == typeof(UIntPtr)) return true;
                    if (!ft.IsValueType) return true; // reference type field (class)
                    if (!ft.IsPrimitive && ContainsPointerFields(ft)) return true;
                }
                return false;
            });
        }

        /// <summary>
        /// Whether a launch splits an argument of type <paramref name="type"/> into its fields, one value for each field the parameter
        /// has in the IR (<see cref="SpawnDev.ILGPU.CodeGen.KernelArgumentFields"/>): a struct holding views, and a view with numbers of
        /// its own (a strided 1D view; in an explicitly grouped kernel a 2D or 3D view too, which other kernels bind with a buffer for
        /// those numbers). The WGSL generator decides the same way.
        /// </summary>
        private static bool SplitsIntoFields(Type type, bool explicitlyGrouped) =>
            (_splitsIntoFields.GetOrAdd(type, static t =>
            {
                if (!t.IsValueType || t.IsPrimitive) return 0;
                if (!typeof(IArrayView).IsAssignableFrom(t)) return ContainsPointerFields(t) ? 3 : 0;
                if (!t.IsGenericType) return 0;
                var definition = t.GetGenericTypeDefinition();
                if (definition != typeof(ArrayView1D<,>) && definition != typeof(ArrayView2D<,>) && definition != typeof(ArrayView3D<,>)) return 0;
                return !SpawnDev.ILGPU.CodeGen.KernelArgumentFields.HasShapeValues(t) ? 0 : definition == typeof(ArrayView1D<,>) ? 3 : 2;
            }) & (explicitlyGrouped ? 2 : 1)) != 0;
        private static readonly ConcurrentDictionary<Type, int> _splitsIntoFields = new();

        private class ReflectionMetadataCache
        {
            public PropertyInfo? BaseViewProperty { get; set; }
            public PropertyInfo? IntLengthProperty { get; set; }
            public PropertyInfo? LengthProperty { get; set; }
            public PropertyInfo? WidthProperty { get; set; }
            public FieldInfo? XField { get; set; }
            public FieldInfo? YField { get; set; }
            public FieldInfo? ZField { get; set; }
            public PropertyInfo? XProperty { get; set; }
            public PropertyInfo? YProperty { get; set; }
            public PropertyInfo? ZProperty { get; set; }
        }

        private static ReflectionMetadataCache GetOrCreateReflectionCache(Type type)
        {
            if (!WebGPUBackend.EnableReflectionCaching)
                return BuildReflectionCache(type);

            return _reflectionCache.GetOrAdd(type, BuildReflectionCache);
        }

        [DynamicDependency(nameof(global::SpawnDev.ILGPU.BrowserTrimRoots.ViewMembers), typeof(global::SpawnDev.ILGPU.BrowserTrimRoots))]
        [UnconditionalSuppressMessage("Trimming", "IL2070", Justification = global::ILGPU.Util.TrimmingAnnotations.RootedViewMembers)]
        private static ReflectionMetadataCache BuildReflectionCache(Type type)
        {
            var flags = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
            return new ReflectionMetadataCache
            {
                BaseViewProperty = type.GetProperty("BaseView", flags),
                IntLengthProperty = type.GetProperty("IntLength", flags),
                LengthProperty = type.GetProperty("Length", flags),
                WidthProperty = type.GetProperty("Width", flags),
                XField = type.GetField("X", flags),
                YField = type.GetField("Y", flags),
                ZField = type.GetField("Z", flags),
                XProperty = type.GetProperty("X", flags),
                YProperty = type.GetProperty("Y", flags),
                ZProperty = type.GetProperty("Z", flags)
            };
        }

        private static GPUBuffer GetPooledScalarBuffer(GPUDevice device)
        {
            if (!WebGPUBackend.EnableBufferPooling)
                return CreateScalarBuffer(device);

            // This device's pool only - a buffer from another device is rejected by the driver.
            var pool = PoolFor(device);
            if (pool.Count > 0)
            {
                var buffer = pool[pool.Count - 1];
                pool.RemoveAt(pool.Count - 1);
                return buffer;
            }

            return CreateScalarBuffer(device);
        }

        // internal: WebGPUDispatchPlan returns its retained scalar buffers here on Dispose.
        /// <summary>Scalar buffers destroyed because pooling is OFF.</summary>
        public static long ScalarDestroyedByPoolingOff;
        /// <summary>Scalar buffers destroyed because the pool was already full.</summary>
        /// <remarks>
        /// 🔴 WHY THESE COUNTERS EXIST. Enabling the bind-group cache on Kokoro gives 330 GPU errors, every
        /// one of them [Buffer "PooledScalar"] used in submit while destroyed. Two genuine causes were found
        /// and fixed (stale scalars under batching; destroying cached buffers while a batch is open) and
        /// NEITHER was this one. There are exactly three places a buffer with that label can be destroyed,
        /// and guessing between them by inspection has already failed twice - so each counts itself.
        /// </remarks>
        public static long ScalarDestroyedByPoolOverflow;
        /// <summary>Scalar buffers destroyed with a bind-group cache entry.</summary>
        public static long ScalarDestroyedByCacheEntry;

        /// <summary>Scalar buffers currently parked across every device's pool, available for reuse.</summary>
        public static int PooledScalarBufferCount
        {
            get
            {
                if (_scalarBufferPools == null) return 0;
                int n = 0;
                foreach (var kv in _scalarBufferPools) n += kv.Value.Count;
                return n;
            }
        }

        /// <summary>
        /// Returns a scalar buffer to <paramref name="device"/>'s pool. The device is REQUIRED: a
        /// GPUBuffer belongs to exactly one device and reusing it on another is a driver error, not a
        /// performance question. See the <c>_scalarBufferPools</c> note.
        /// </summary>
        internal static void ReturnPooledScalarBuffer(GPUBuffer buffer, GPUDevice device)
        {
            if (!WebGPUBackend.EnableBufferPooling)
            {
                ScalarDestroyedByPoolingOff++;
                buffer.Destroy();
                buffer.Dispose();
                return;
            }

            var pool = PoolFor(device);
            // 🔴 THE CAP MUST EXCEED THE PEAK PER-FLUSH DISPATCH COUNT OR POOLING BUYS NOTHING.
            // Buffers are returned in FlushPending, so a batch of D dispatches returns D buffers at
            // once. A cap below D sends the excess straight to Destroy - the exact per-dispatch
            // driver churn pooling exists to remove, just moved to the flush. MEASURED: one Kokoro
            // TTS pass on WebGPU is ~15,450 scalar buffers across THREE drains, i.e. thousands per
            // flush, so the old cap of 64 would have overflowed on ~99% of them. At 256 bytes each
            // the cap costs 256 * MaxPooledScalarBuffers bytes of GPU memory - 2 MB at the default.
            if (pool.Count < WebGPUBackend.MaxPooledScalarBuffers)
            {
                pool.Add(buffer);
            }
            else
            {
                ScalarDestroyedByPoolOverflow++;
                buffer.Destroy();
                buffer.Dispose();
            }
        }

        private static GPUBuffer CreateScalarBuffer(GPUDevice device)
        {
            return device.CreateBuffer(new GPUBufferDescriptor
            {
                Label = "PooledScalar",
                Size = 256,
                Usage = GPUBufferUsage.Storage | GPUBufferUsage.CopyDst,
                MappedAtCreation = false
            });
        }

        private WebGPUAccelerator(Context context, Device device) : base(context, device) { }

        /// <summary>
        /// Creates a new WebGPU accelerator asynchronously with default options.
        /// </summary>
        /// <param name="context">The ILGPU context.</param>
        /// <param name="device">The WebGPU device to use.</param>
        /// <returns>A task that represents the async creation of the accelerator.</returns>
        public static Task<WebGPUAccelerator> CreateAsync(Context context, WebGPUILGPUDevice device)
            => CreateAsync(context, device, null);

        /// <summary>
        /// Creates a new WebGPU accelerator asynchronously with the specified options.
        /// </summary>
        /// <param name="context">The ILGPU context.</param>
        /// <param name="device">The WebGPU device to use.</param>
        /// <param name="options">The backend configuration options (null for defaults).</param>
        /// <returns>A task that represents the async creation of the accelerator.</returns>
        public static async Task<WebGPUAccelerator> CreateAsync(Context context, WebGPUILGPUDevice device, WebGPUBackendOptions? options)
        {
            var accelerator = new WebGPUAccelerator(context, device);
            // PersistentShaderCache (opt-in): the stored shaders' OPFS read and import run while the device is set up below, and are
            // awaited before this returns, so none of the caller's kernels loads ahead of them. Once per page.
            var storedShaders = PersistentShaderCache.ImportOnceAsync();
            accelerator.NativeAccelerator = await device.NativeDevice.CreateAcceleratorAsync();
            accelerator.MaxBufferLengthInBytes = accelerator.NativeAccelerator.MaxBufferLengthInBytes;
            // F64ErrorTermGuard.Auto: guard the Dekker / Ozaki error-free transforms only on a device whose compiler breaks
            // them (WebGPUF64ReassociationProbe), so a device that keeps them runs the unguarded (faster) code. Started as soon as the
            // device exists and awaited at the end, so its shader compile overlaps the rest of the creation (the backend's
            // .NET setup, the helper script, the byte kernels); decided before any kernel of the
            // caller is compiled (the choice is part of every f64 kernel's code and cache key).
            // NativeF16Mode.Auto (5.4.58): the same probe checks that native f16 results are f16 values, on a device that has
            // shader-f16; a device that returns them unrounded gets the emulated f16 path (also part of every Half kernel).
            var opts = options ?? WebGPUBackendOptions.Default;
            bool probeF64 = opts.F64ErrorTermGuard == F64ErrorTermGuard.Auto;
            bool probeF16 = ProbesNativeF16(opts, accelerator.NativeAccelerator.EnabledFeatures);
            Task<WebGPUF64ReassociationProbe.Answer>? numericsProbe = probeF64 || probeF16
                ? WebGPUF64ReassociationProbe.ProbeAsync(accelerator.NativeAccelerator, AdapterKey(device), probeF16)
                : null;
            accelerator.NativeAccelerator.DeviceLost += (reason, msg) => accelerator.DeviceLost?.Invoke(reason, msg);
            // Purge our references to a shader BEFORE the native accelerator disposes it (LRU eviction or an
            // explicit ClearShaderCache), so no cache can hand back a released pipeline.
            accelerator.NativeAccelerator.ShaderEvicting += accelerator.OnShaderEvicting;
            accelerator.Backend = new WebGPUBackend(context, options ?? WebGPUBackendOptions.Default, accelerator.NativeAccelerator.EnabledFeatures);
            accelerator.Backend.DefaultMaxWorkgroupSize = accelerator.MaxNumThreadsPerGroup;
            accelerator.Backend.DeviceWarpSize = accelerator.WarpSize;
            accelerator.Backend.GuardAppleCompiler = WebGPUBackend.IsAppleVendor(device.NativeDevice.Vendor);
            ShaderText.PlainSearch |= accelerator.Backend.GuardAppleCompiler;
            if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPU-Init] DefaultMaxWorkgroupSize set to {accelerator.Backend.DefaultMaxWorkgroupSize} (MaxNumThreadsPerGroup={accelerator.MaxNumThreadsPerGroup})");
            accelerator.Init(accelerator.Backend);
            accelerator.DefaultStream = accelerator.CreateStreamInternal();
            // Wire flush callback so WebGPUBuffer readback operations auto-flush pending dispatches
            accelerator.NativeAccelerator.FlushPendingCommands = () => accelerator.FlushPendingCommands();
            // The plain-dispatch batch submits through the helper script; without it dispatches stay per-dispatch.
            await WebGPUDispatchPlan.TryLoadHelperAsync();
            WebGPUDispatchPlan.HurryWaits(accelerator.NativeAccelerator.NativeDevice!);

            // Update device capabilities from actual enabled features (Float16, Float64, Int64)
            if (device.Capabilities is WebGPUCapabilityContext webCaps)
                webCaps.UpdateFromEnabledFeatures(accelerator.NativeAccelerator.EnabledFeatures);

            // Always log detected features (important for diagnostics)
            var features = accelerator.NativeAccelerator.EnabledFeatures;
            if (features.Count > 0)
            {
                if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPU] Enabled features ({features.Count}): {string.Join(", ", features)}");
            }
            else
                if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log("[WebGPU] No optional features detected");

            // The byte kernels behind an unaligned MemSet / copy: compiled here, while the caller awaits anyway, instead of
            // synchronously on the page thread at the first unaligned call. (CreateFromExternalDevice is synchronous and
            // keeps the load at first use.)
            await WebGPUMemoryBuffer.PreloadByteKernelsAsync(accelerator);

            // F64ErrorTermGuard.Auto / NativeF16Mode.Auto: the probe started above ran while the helper script and the byte
            // kernels loaded.
            if (numericsProbe != null)
            {
                var answer = await numericsProbe;
                if (probeF64) accelerator.Backend.GuardF64ErrorTerms = answer.F64Breaks;
                if (probeF16) accelerator.Backend.NativeF16Unrounded = answer.F16Unrounded;
            }
            if (device.Capabilities is WebGPUCapabilityContext probedCaps)
                probedCaps.Float16Native = accelerator.Backend.HasShaderF16;

            await storedShaders;
            return accelerator;
        }

        /// <summary>The per-process probe cache key of a device's adapter.</summary>
        internal static string AdapterKey(WebGPUILGPUDevice device) =>
            $"{device.NativeDevice.Vendor}|{device.NativeDevice.Architecture}|{device.NativeDevice.Name}";

        /// <summary>True when <see cref="NativeF16Mode.Auto"/> has a native f16 to check (the device has shader-f16).</summary>
        static bool ProbesNativeF16(WebGPUBackendOptions options, HashSet<string> enabledFeatures) =>
            options.NativeF16 == NativeF16Mode.Auto && !WebGPUBackend.ForceEmulatedF16 && enabledFeatures.Contains("shader-f16");

        static async Task ResolveExternalProbeAsync(WebGPUAccelerator accelerator, string adapterKey, bool probeF64, bool probeF16)
        {
            try
            {
                var answer = await WebGPUF64ReassociationProbe.ProbeAsync(accelerator.NativeAccelerator, adapterKey, probeF16);
                if (probeF64) accelerator.Backend.GuardF64ErrorTerms = answer.F64Breaks;
                if (probeF16) accelerator.Backend.NativeF16Unrounded = answer.F16Unrounded;
                if (accelerator.Device.Capabilities is WebGPUCapabilityContext caps) caps.Float16Native = accelerator.Backend.HasShaderF16;
            }
            catch { /* the probe already falls back to guarded and emulated; an accelerator disposed meanwhile keeps both */ }
        }

        /// <summary>
        /// Creates a new WebGPU accelerator from an externally-provided GPUDevice.
        /// This is used when sharing a device with another library (e.g., ONNX Runtime Web).
        /// The external device is used directly — no adapter probing or device creation.
        /// </summary>
        /// <param name="context">The ILGPU context.</param>
        /// <param name="externalDevice">An existing GPUDevice (e.g., from ort.env.webgpu.device).</param>
        /// <param name="options">The backend configuration options (null for defaults).</param>
        /// <returns>A new WebGPU accelerator using the external device.</returns>
        public static WebGPUAccelerator CreateFromExternalDevice(Context context, GPUDevice externalDevice, WebGPUBackendOptions? options = null)
        {
            var ilgpuDevice = new WebGPUILGPUDevice(externalDevice);
            var accelerator = new WebGPUAccelerator(context, ilgpuDevice);
            // PersistentShaderCache (opt-in): started, not awaited (this path is synchronous); a kernel loaded before the import
            // lands is generated as before. An app that needs the import first awaits PersistentShaderCache.ImportOnceAsync().
            _ = PersistentShaderCache.ImportOnceAsync();
            accelerator.NativeAccelerator = WebGPUNativeAccelerator.CreateFromExternalDevice(externalDevice);
            accelerator.MaxBufferLengthInBytes = accelerator.NativeAccelerator.MaxBufferLengthInBytes;
            accelerator.NativeAccelerator.DeviceLost += (reason, msg) => accelerator.DeviceLost?.Invoke(reason, msg);
            // Purge our references to a shader BEFORE the native accelerator disposes it (LRU eviction or an
            // explicit ClearShaderCache), so no cache can hand back a released pipeline.
            accelerator.NativeAccelerator.ShaderEvicting += accelerator.OnShaderEvicting;
            accelerator.Backend = new WebGPUBackend(context, options ?? WebGPUBackendOptions.Default, accelerator.NativeAccelerator.EnabledFeatures);
            accelerator.Backend.DefaultMaxWorkgroupSize = accelerator.MaxNumThreadsPerGroup;
            accelerator.Backend.DeviceWarpSize = accelerator.WarpSize;
            try { using var adapterInfo = externalDevice.AdapterInfo; accelerator.Backend.GuardAppleCompiler = WebGPUBackend.IsAppleVendor(adapterInfo?.Vendor); }
            catch { accelerator.Backend.GuardAppleCompiler = true; } // unknown adapter: guarded is correct everywhere
            ShaderText.PlainSearch |= accelerator.Backend.GuardAppleCompiler;
            accelerator.Init(accelerator.Backend);
            accelerator.DefaultStream = accelerator.CreateStreamInternal();
            accelerator.NativeAccelerator.FlushPendingCommands = () => accelerator.FlushPendingCommands();

            // F64ErrorTermGuard.Auto on this synchronous path: guarded (correct everywhere) until the probe answers, then
            // the device's answer for kernels compiled after it (an app that creates the accelerator and loads its f64
            // kernels right away keeps them guarded; F64ErrorTermGuard.On / Off are exact).
            // NativeF16Mode.Auto likewise: emulated f16 (correct everywhere) until the probe answers.
            var extOpts = options ?? WebGPUBackendOptions.Default;
            bool extProbeF64 = extOpts.F64ErrorTermGuard == F64ErrorTermGuard.Auto;
            bool extProbeF16 = ProbesNativeF16(extOpts, accelerator.NativeAccelerator.EnabledFeatures);
            if (extProbeF64) accelerator.Backend.GuardF64ErrorTerms = true;
            if (extProbeF16) accelerator.Backend.NativeF16Unrounded = true;
            if (extProbeF64 || extProbeF16)
            {
                string key;
                try { using var info = externalDevice.AdapterInfo; key = $"{info?.Vendor}|{info?.Architecture}|{info?.Device}|{info?.Description}"; }
                catch { key = "external"; }
                _ = ResolveExternalProbeAsync(accelerator, key, extProbeF64, extProbeF16);
            }

            // Update device capabilities from actual enabled features (Float16, Float64, Int64)
            if (ilgpuDevice.Capabilities is WebGPUCapabilityContext webCaps)
            {
                webCaps.UpdateFromEnabledFeatures(accelerator.NativeAccelerator.EnabledFeatures);
                webCaps.Float16Native = accelerator.Backend.HasShaderF16; // emulated until the NativeF16 probe answers
            }

            var features = accelerator.NativeAccelerator.EnabledFeatures;
            if (features.Count > 0)
            {
                if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPU] Enabled features ({features.Count}): {string.Join(", ", features)}");
            }
            else
                if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log("[WebGPU] No optional features detected");

            if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log("[WebGPU] Accelerator created from external GPUDevice");
            return accelerator;
        }

        /// <inheritdoc/>
        protected override WebGPUKernel CreateKernel(WebGPUCompiledKernel compiledKernel)
        {
            return new WebGPUKernel(this, compiledKernel, null);
        }

        /// <inheritdoc/>
        public override bool SupportsBoxedLaunch => true;

        /// <inheritdoc/>
        protected override WebGPUKernel CreateKernel(WebGPUCompiledKernel compiledKernel, MethodInfo launcher)
        {
            return new WebGPUKernel(this, compiledKernel, launcher);
        }

        /// <inheritdoc/>
        protected override MethodInfo GenerateKernelLauncherMethod(WebGPUCompiledKernel kernel, int customGroupSize)
        {
            var parameters = kernel.EntryPoint.Parameters;
            var indexType = kernel.EntryPoint.KernelIndexType;
            var argTypes = new List<Type> { typeof(Kernel), typeof(AcceleratorStream), indexType };
            for (int i = 0; i < parameters.Count; i++) argTypes.Add(parameters[i]);

            var dynamicMethod = new DynamicMethod("WebGPULauncher", typeof(void), argTypes.ToArray(), typeof(WebGPUAccelerator).Module);
            var ilGenerator = dynamicMethod.GetILGenerator();
            var argsLocal = ilGenerator.DeclareLocal(typeof(object[]));

            ilGenerator.Emit(OpCodes.Ldc_I4, parameters.Count);
            ilGenerator.Emit(OpCodes.Newarr, typeof(object));
            ilGenerator.Emit(OpCodes.Stloc, argsLocal);

            for (int i = 0; i < parameters.Count; i++)
            {
                ilGenerator.Emit(OpCodes.Ldloc, argsLocal);
                ilGenerator.Emit(OpCodes.Ldc_I4, i);
                ilGenerator.Emit(OpCodes.Ldarg, i + 3);
                var paramType = parameters[i];
                if (paramType.IsValueType) ilGenerator.Emit(OpCodes.Box, paramType);
                ilGenerator.Emit(OpCodes.Stelem_Ref);
            }

            ilGenerator.Emit(OpCodes.Ldarg_0);
            ilGenerator.Emit(OpCodes.Ldarg_1);
            ilGenerator.Emit(OpCodes.Ldarg_2);
            if (indexType.IsValueType) ilGenerator.Emit(OpCodes.Box, indexType);

            ilGenerator.Emit(OpCodes.Ldloc, argsLocal);
            ilGenerator.EmitCall(OpCodes.Call, RunKernelMethod, null);
            ilGenerator.Emit(OpCodes.Ret);

            return dynamicMethod;
        }

        /// <summary>
        /// Per argument type: a delegate returning the contiguous base view of a 1D view argument (<c>ArrayView&lt;T&gt;</c>
        /// or <c>ArrayView1D&lt;T, TStride&gt;</c>), or null for anything else (2D/3D views, structs, scalars), which take the
        /// general path.
        /// </summary>
        /// <remarks>
        /// The general path read the base view with <c>PropertyInfo.GetValue</c> and extracted the view's dimensions by
        /// reflection for EVERY view argument of every dispatch - only to discard them, since a 1D view never needs the
        /// stride buffer they feed. In the browser that is interpreted reflection, several microseconds a call.
        /// </remarks>
        private static Func<object, IContiguousArrayView>? GetOneDViewAccessor(Type t)
            => _oneDViewAccessors.GetOrAdd(t, static tt => BuildOneDViewAccessor(tt));
        private static readonly ConcurrentDictionary<Type, Func<object, IContiguousArrayView>?> _oneDViewAccessors = new();
        [UnconditionalSuppressMessage("Trimming", "IL2060", Justification = global::ILGPU.Util.TrimmingAnnotations.UnconstrainedGeneric)]
        private static Func<object, IContiguousArrayView>? BuildOneDViewAccessor(Type t)
        {
            if (!t.IsValueType) return null;
            if (typeof(IContiguousArrayView).IsAssignableFrom(t)) return static o => (IContiguousArrayView)o;
            if (t.IsGenericType && t.GetGenericTypeDefinition() == typeof(ArrayView1D<,>))
            {
                var m = typeof(WebGPUAccelerator).GetMethod(nameof(OneDBaseView), BindingFlags.NonPublic | BindingFlags.Static)!
                    .MakeGenericMethod(t.GetGenericArguments());
                return (Func<object, IContiguousArrayView>)m.CreateDelegate(typeof(Func<object, IContiguousArrayView>));
            }
            return null;
        }
        private static IContiguousArrayView OneDBaseView<T, TStride>(object o)
            where T : unmanaged where TStride : struct, IStride1D
            => ((ArrayView1D<T, TStride>)o).BaseView;

        /// <summary>
        /// DIAGNOSTIC ABLATION - NOTHING IS DISPATCHED WHILE SET (results are garbage). <see cref="RunKernel"/> returns at
        /// entry, so a workload timed with this set costs everything EXCEPT the per-dispatch WebGPU work (shader resolve,
        /// argument build, bind group, encode). The difference to a normal run is that work, measured without the
        /// per-dispatch stopwatches of <see cref="Backend.WebGPUBackend.EnableDispatchProfiling"/>, which in a browser's
        /// interpreter cost a large share of what they time. Off by default; never set it outside a measurement.
        /// </summary>
        public static bool DiagSkipRunKernel;

        /// <summary>
        /// DIAGNOSTIC ABLATION - NOTHING IS DISPATCHED WHILE SET (results are garbage). Ends <see cref="RunKernel"/> early
        /// at a stage boundary, so a timed workload pays only the stages before it, in pipeline order: 1 = after shader
        /// resolve, 4 = after the argument expansion + scalar-manifest lookup, 5 = after the view bindings, 6 = after the
        /// scalar VALUES are packed, 7 = after the scalar buffer is rented, written and bound, 8 = after the spinlock /
        /// binding-count validation, 2 = after the aliasing check (the whole argument build), 3 = after the bind group
        /// and workgroup counts (just before the encode), 9 = after the dispatch is recorded (no dispatch log /
        /// deferral bookkeeping). A normal run adds those and the batch submit. Differences between levels (and <see cref="DiagSkipRunKernel"/> /
        /// a normal run) are each stage's cost with no per-dispatch stopwatch in the way. Each exit cleans up like the
        /// error path. 0 = off (default); never set it outside a measurement.
        /// </summary>
        public static int DiagRunKernelStopAfter;

        /// <summary>
        /// THE REFERENCE scalar packer - the pre-2026-10-01 per-dispatch code, kept verbatim as the oracle for
        /// <see cref="PackScalarsInto"/> (<see cref="Backend.WebGPUBackend.VerifyScalarPacking"/> runs both on every
        /// dispatch and throws on any byte difference). Do not "optimize" it: its value is that it is the old code.
        /// </summary>
        [DynamicDependency(nameof(global::SpawnDev.ILGPU.BrowserTrimRoots.ViewMembers), typeof(global::SpawnDev.ILGPU.BrowserTrimRoots))]
        [UnconditionalSuppressMessage("Trimming", "IL2075", Justification = global::ILGPU.Util.TrimmingAnnotations.RootedViewMembers)]
        private static byte[] PackScalarsLegacy(int totalBytes, Dictionary<int, ScalarPackingEntry> packedScalarLookup,
            List<object?> expandedArgs, IReadOnlyList<ScalarPackingEntry> manifest, WebGPUAccelerator webGpuAccel,
            BindingIntMap viewElementOffsets, BindingIntMap viewElementCounts,
            Dictionary<(int paramIdx, int fieldIdx), int>? coalesceFieldElementOffsets,
            uint dispatchUserDim, uint dispatchUserDimY, uint dispatchUserDimZ, uint dispatchGridX)
        {
            var packedData = new byte[totalBytes];

            // Use packedScalarLookup (effectiveArgsIdx → entry) which correctly handles
            // both regular params and body struct scalar fields (synthetic param indices).
            foreach (var kvp in packedScalarLookup)
            {
                int effectiveArgsIdx = kvp.Key;
                var entry = kvp.Value;
                var arg = expandedArgs[effectiveArgsIdx];
                int byteOffset = entry.ByteOffset;

                if (WebGPUBackend.VerboseLogging)
                    WebGPUBackend.Log($"[WebGPU-Debug] Packing scalar param {entry.ParamIndex} (effectiveArgs[{effectiveArgsIdx}]) at byte offset {byteOffset}: {arg}");

                // Unwrap SpecializedValue<T> to extract the inner T value
                if (arg != null && arg.GetType().IsGenericType && 
                    arg.GetType().Name.StartsWith("SpecializedValue", StringComparison.Ordinal))
                {
                    arg = arg.GetType().GetProperty("Value")!.GetValue(arg);
                }

                if (arg is int iVal)
                    BitConverter.GetBytes(iVal).CopyTo(packedData, byteOffset);
                else if (arg is float fVal)
                    BitConverter.GetBytes(fVal).CopyTo(packedData, byteOffset);
                else if (arg is uint uiVal)
                    BitConverter.GetBytes(uiVal).CopyTo(packedData, byteOffset);
                else if (arg is long lVal)
                {
                    // emu_i64: pack as two u32 values (low word, high word)
                    BitConverter.GetBytes((uint)(lVal & 0xFFFFFFFFL)).CopyTo(packedData, byteOffset);
                    if (byteOffset + 4 < packedData.Length)
                BitConverter.GetBytes((uint)((lVal >> 32) & 0xFFFFFFFFL)).CopyTo(packedData, byteOffset + 4);
                }
                else if (arg is ulong ulVal)
                {
                    // emu_u64: pack as two u32 values (low word, high word)
                    BitConverter.GetBytes((uint)(ulVal & 0xFFFFFFFFL)).CopyTo(packedData, byteOffset);
                    if (byteOffset + 4 < packedData.Length)
                BitConverter.GetBytes((uint)((ulVal >> 32) & 0xFFFFFFFFL)).CopyTo(packedData, byteOffset + 4);
                }
                else if (arg is LongIndex1D li1)
                {
                    // LongIndex1D wraps a long — pack as emu_i64 (two u32 values)
                    long rawVal = li1.X;
                    BitConverter.GetBytes((uint)(rawVal & 0xFFFFFFFFL)).CopyTo(packedData, byteOffset);
                    if (byteOffset + 4 < packedData.Length)
                BitConverter.GetBytes((uint)((rawVal >> 32) & 0xFFFFFFFFL)).CopyTo(packedData, byteOffset + 4);
                }
                else if (arg is LongIndex2D li2)
                {
                    // LongIndex2D: pack X then Y as two emu_i64 pairs
                    BitConverter.GetBytes((uint)(li2.X & 0xFFFFFFFFL)).CopyTo(packedData, byteOffset);
                    if (byteOffset + 4 < packedData.Length)
                BitConverter.GetBytes((uint)((li2.X >> 32) & 0xFFFFFFFFL)).CopyTo(packedData, byteOffset + 4);
                    if (byteOffset + 8 < packedData.Length)
                BitConverter.GetBytes((uint)(li2.Y & 0xFFFFFFFFL)).CopyTo(packedData, byteOffset + 8);
                    if (byteOffset + 12 < packedData.Length)
                BitConverter.GetBytes((uint)((li2.Y >> 32) & 0xFFFFFFFFL)).CopyTo(packedData, byteOffset + 12);
                }
                else if (arg is LongIndex3D li3)
                {
                    // LongIndex3D: pack X, Y, Z as three emu_i64 pairs
                    BitConverter.GetBytes((uint)(li3.X & 0xFFFFFFFFL)).CopyTo(packedData, byteOffset);
                    if (byteOffset + 4 < packedData.Length)
                BitConverter.GetBytes((uint)((li3.X >> 32) & 0xFFFFFFFFL)).CopyTo(packedData, byteOffset + 4);
                    if (byteOffset + 8 < packedData.Length)
                BitConverter.GetBytes((uint)(li3.Y & 0xFFFFFFFFL)).CopyTo(packedData, byteOffset + 8);
                    if (byteOffset + 12 < packedData.Length)
                BitConverter.GetBytes((uint)((li3.Y >> 32) & 0xFFFFFFFFL)).CopyTo(packedData, byteOffset + 12);
                    if (byteOffset + 16 < packedData.Length)
                BitConverter.GetBytes((uint)(li3.Z & 0xFFFFFFFFL)).CopyTo(packedData, byteOffset + 16);
                    if (byteOffset + 20 < packedData.Length)
                BitConverter.GetBytes((uint)((li3.Z >> 32) & 0xFFFFFFFFL)).CopyTo(packedData, byteOffset + 20);
                }
                else if (arg is double dVal)
                {
                    if (webGpuAccel.Backend.EnableF64Emulation)
                    {
                // Write full 64-bit IEEE-754 as 2 u32 values
                BitConverter.GetBytes(dVal).CopyTo(packedData, byteOffset);
                    }
                    else
                    {
                BitConverter.GetBytes((float)dVal).CopyTo(packedData, byteOffset);
                    }
                }
                else if (arg is global::ILGPU.Half hVal)
                {
                    // Half occupies 2 bytes but is packed into a u32 slot.
                    // Place the raw f16 bits in the low 16 bits so the WGSL
                    // bitcast<vec2<f16>>(u32).x pattern extracts the correct value.
                    ushort rawBits = global::ILGPU.Interop.FloatAsInt(hVal);
                    BitConverter.GetBytes(rawBits).CopyTo(packedData, byteOffset);
                }
                else if (arg is byte bVal)
                    BitConverter.GetBytes((uint)bVal).CopyTo(packedData, byteOffset);
                else if (arg is bool blVal)
                    BitConverter.GetBytes(blVal ? 1u : 0u).CopyTo(packedData, byteOffset);
                else if (arg is Index1D idx1)
                    BitConverter.GetBytes(idx1.X).CopyTo(packedData, byteOffset);
                else if (arg is Index2D idx2)
                {
                    BitConverter.GetBytes(idx2.X).CopyTo(packedData, byteOffset);
                    if (byteOffset + 4 < packedData.Length)
                BitConverter.GetBytes(idx2.Y).CopyTo(packedData, byteOffset + 4);
                }
                else if (arg is Index3D idx3)
                {
                    BitConverter.GetBytes(idx3.X).CopyTo(packedData, byteOffset);
                    if (byteOffset + 4 < packedData.Length)
                BitConverter.GetBytes(idx3.Y).CopyTo(packedData, byteOffset + 4);
                    if (byteOffset + 8 < packedData.Length)
                BitConverter.GetBytes(idx3.Z).CopyTo(packedData, byteOffset + 8);
                }
                else if (arg != null && (arg.GetType().IsValueType
                    || arg.GetType().IsDefined(typeof(System.Runtime.CompilerServices.CompilerGeneratedAttribute), false)))
                {
                    // Fallback for value types and capturing lambda display classes:
                    // serialize field bytes directly
                    if (arg.GetType().IsValueType)
                    {
                int structSize = global::ILGPU.Interop.SizeOf(arg.GetType());
                byte[] bytes = new byte[structSize];
                GetCopyStructMethod(arg.GetType()).Invoke(null, new object[] { arg, bytes });
                int copyLen = Math.Min(structSize, packedData.Length - byteOffset);
                Array.Copy(bytes, 0, packedData, byteOffset, copyLen);
                    }
                    else
                    {
                // Display class: flatten instance fields
                var fields = arg.GetType().GetFields(
                    System.Reflection.BindingFlags.Instance |
                    System.Reflection.BindingFlags.Public |
                    System.Reflection.BindingFlags.NonPublic);
                int localOffset = byteOffset;
                foreach (var f in fields)
                {
                    var val = f.GetValue(arg)!;
                    int fieldSize = global::ILGPU.Interop.SizeOf(f.FieldType);
                    var fieldBytes = new byte[fieldSize];
                    GetCopyStructMethod(f.FieldType).Invoke(
                        null, new object[] { val, fieldBytes });
                    int copyLen = Math.Min(fieldSize,
                        packedData.Length - localOffset);
                    Array.Copy(fieldBytes, 0, packedData,
                        localOffset, copyLen);
                    localOffset += fieldSize;
                }
                    }
                }
                else if (arg != null)
                    throw new NotSupportedException($"Unsupported packed scalar type: {arg.GetType()}");

            }

            // --- Pack view element offsets and counts ---
            // For each IsViewOffset entry in the manifest, pack the element offset.
            // For each IsViewCount entry, pack the true element count for packed-struct views.
            // For each IsCoalesceFieldOffset entry, pack the field's u32-slot offset within
            // its coalesced shared buffer (computed during coalesce-processing pre-pass).
            foreach (var entry in manifest)
            {
                if (entry.IsExplicitIndex)
                {
                    // an explicit kernel's Index argument component, as passed (dispatchUserDim* carry it, see RunKernel)
                    uint component = entry.UserDimAxis switch { 1 => dispatchUserDimY, 2 => dispatchUserDimZ, WGSLKernelFunctionGenerator.GridXAxis => dispatchGridX, _ => dispatchUserDim };
                    BitConverter.GetBytes(component).CopyTo(packedData, entry.ByteOffset);
                    continue;
                }
                if (entry.IsUserDim)
                {
                    // 0 (no dimension) = no limit, matching the old override's default.
                    uint axisDim = entry.UserDimAxis switch { 1 => dispatchUserDimY, 2 => dispatchUserDimZ, WGSLKernelFunctionGenerator.GridXAxis => dispatchGridX, _ => dispatchUserDim };
                    uint ud = axisDim > 0 ? axisDim : uint.MaxValue;
                    BitConverter.GetBytes(ud).CopyTo(packedData, entry.ByteOffset);
                    continue;
                }
                if (entry.IsCoalesceFieldOffset)
                {
                    int byteOffset = entry.ByteOffset;
                    if (byteOffset + 4 > packedData.Length)
                    {
                var newData = new byte[byteOffset + 4];
                Array.Copy(packedData, newData, packedData.Length);
                packedData = newData;
                    }
                    int slotOffset = 0;
                    if (coalesceFieldElementOffsets != null
                && coalesceFieldElementOffsets.TryGetValue((entry.CoalesceBodyStructParamIndex, entry.CoalesceFieldIndex), out int co))
                slotOffset = co;
                    BitConverter.GetBytes(slotOffset).CopyTo(packedData, byteOffset);
                    if (WebGPUBackend.VerboseLogging)
                WebGPUBackend.Log($"[WebGPU-Coalesce] Packed coalesce field offset: param={entry.CoalesceBodyStructParamIndex}, field={entry.CoalesceFieldIndex}, slotOffset={slotOffset}, byteOffset={byteOffset}");
                    continue;
                }
                if (entry.IsViewOffset)
                {
                    int byteOffset = entry.ByteOffset;
                    if (byteOffset + 4 > packedData.Length)
                    {
                // Extend packedData if needed (view offsets may extend beyond user scalars)
                var newData = new byte[byteOffset + 4];
                Array.Copy(packedData, newData, packedData.Length);
                packedData = newData;
                    }
                    int elemOffset = viewElementOffsets.TryGetValue(entry.ViewBindingIndex, out int eo) ? eo : 0;
                    BitConverter.GetBytes(elemOffset).CopyTo(packedData, byteOffset);
                    if (WebGPUBackend.VerboseLogging)
                WebGPUBackend.Log($"[WebGPU-Debug] Packed view offset: binding={entry.ViewBindingIndex}, elemOffset={elemOffset}, byteOffset={byteOffset}");
                }
                else if (entry.IsViewCount)
                {
                    int byteOffset = entry.ByteOffset;
                    if (byteOffset + 4 > packedData.Length)
                    {
                var newData = new byte[byteOffset + 4];
                Array.Copy(packedData, newData, packedData.Length);
                packedData = newData;
                    }
                    int elemCount = viewElementCounts.TryGetValue(entry.ViewCountBindingIndex, out int ec) ? ec : 0;
                    BitConverter.GetBytes(elemCount).CopyTo(packedData, byteOffset);
                    if (WebGPUBackend.VerboseLogging)
                WebGPUBackend.Log($"[WebGPU-Debug] Packed view count: binding={entry.ViewCountBindingIndex}, elemCount={elemCount}, byteOffset={byteOffset}");
                }
            }
            return packedData;
        }

        private static byte[]? _packedScratch;
        /// <summary>A cleared scratch array of at least <paramref name="length"/> bytes for a batch-mode scalar pack
        /// (BatchWrite copies it out at once, so one array serves every dispatch).</summary>
        private static byte[] RentPackedScratch(int length)
        {
            if (_packedScratch == null || _packedScratch.Length < length)
                _packedScratch = new byte[Math.Max(length, 256)];
            else
                Array.Clear(_packedScratch, 0, length);
            return _packedScratch;
        }

        private static readonly ConcurrentDictionary<Type, PropertyInfo?> _specializedValueProperty = new();
        /// <summary>The <c>Value</c> property of a <c>SpecializedValue&lt;T&gt;</c> type, else null (cached per type - the
        /// check used to be a GetType().Name.StartsWith on every packed scalar of every dispatch).</summary>
        [DynamicDependency(nameof(global::SpawnDev.ILGPU.BrowserTrimRoots.ViewMembers), typeof(global::SpawnDev.ILGPU.BrowserTrimRoots))]
        [UnconditionalSuppressMessage("Trimming", "IL2070", Justification = global::ILGPU.Util.TrimmingAnnotations.RootedViewMembers)]
        private static PropertyInfo? SpecializedValueProperty(Type t) => _specializedValueProperty.GetOrAdd(t, static tt =>
            tt.IsGenericType && tt.Name.StartsWith("SpecializedValue", StringComparison.Ordinal) ? tt.GetProperty("Value") : null);

        /// <summary>
        /// Packs a dispatch's scalar arguments, view element offsets / counts, coalesce field offsets and user
        /// dimensions into <paramref name="data"/> (already zeroed, exactly <see cref="WebGPUCompiledKernel.PackedScalarByteLength"/>
        /// long). Same bytes as <see cref="PackScalarsLegacy"/>, written in place with <see cref="System.Buffers.Binary.BinaryPrimitives"/>:
        /// the legacy code allocated a byte[] per value (BitConverter.GetBytes) and type-tested every scalar's name.
        /// MEASURED 2026-10-01 (Anaglyphohol DAv3 video frame, WebGPU, browser, unprofiled ablation): the packing
        /// step was ~6.3 ms of a ~46 ms frame across 789 dispatches.
        /// </summary>
        /// <param name="data">The destination bytes (already zeroed).</param>
        /// <param name="scalarBytes">The scalar-slot length the legacy packer wrote the scalars into BEFORE growing its
        /// array for view offsets - its "next word only if inside the array" bounds are against this, not the final length.</param>
        /// <param name="packedScalarLookup">Scalar packing entries keyed by index into <paramref name="expandedArgs"/>.</param>
        /// <param name="expandedArgs">The dispatch's expanded kernel arguments.</param>
        /// <param name="manifest">The kernel's scalar packing manifest (view offset/count, coalesce offset and user-dimension slots).</param>
        /// <param name="f64Emulation">True to write doubles as 8 IEEE-754 bytes; false writes them as f32.</param>
        /// <param name="viewElementOffsets">Element offset per view binding index.</param>
        /// <param name="viewElementCounts">Element count per view binding index.</param>
        /// <param name="coalesceFieldElementOffsets">Element offset per coalesced (param, field), or null.</param>
        /// <param name="dispatchUserDim">The user dispatch size in X (0 writes <see cref="uint.MaxValue"/>).</param>
        /// <param name="dispatchUserDimY">The user dispatch size in Y (0 writes <see cref="uint.MaxValue"/>).</param>
        /// <param name="dispatchUserDimZ">The user dispatch size in Z (0 writes <see cref="uint.MaxValue"/>).</param>
        /// <param name="dispatchGridX">The Grid.DimX of an explicitly grouped launch.</param>
        private static void PackScalarsInto(Span<byte> data, int scalarBytes, Dictionary<int, ScalarPackingEntry> packedScalarLookup,
            List<object?> expandedArgs, ScalarPackingEntry[] manifest, bool f64Emulation,
            BindingIntMap viewElementOffsets, BindingIntMap viewElementCounts,
            Dictionary<(int paramIdx, int fieldIdx), int>? coalesceFieldElementOffsets,
            uint dispatchUserDim, uint dispatchUserDimY, uint dispatchUserDimZ, uint dispatchGridX)
        {
            var all = data;
            data = all.Slice(0, Math.Min(scalarBytes, all.Length));   // the scalar loop sees the legacy pre-growth array
            foreach (var kvp in packedScalarLookup)
            {
                var entry = kvp.Value;
                var arg = expandedArgs[kvp.Key];
                int o = entry.ByteOffset;
                if (WebGPUBackend.VerboseLogging)
                    WebGPUBackend.Log($"[WebGPU-Debug] Packing scalar param {entry.ParamIndex} (effectiveArgs[{kvp.Key}]) at byte offset {o}: {arg}");
                if (arg != null && SpecializedValueProperty(arg.GetType()) is { } svp) arg = svp.GetValue(arg);
                switch (arg)
                {
                    case int v: WriteI32(data, o, v); break;
                    case float v: WriteF32(data, o, v); break;
                    case uint v: WriteU32(data, o, v); break;
                    // emu_i64 / emu_u64 / LongIndex: two u32 words (low, high) per component; each later word only
                    // if it lies inside the array (the legacy bound - kept, it decides how a short slot truncates).
                    case long v: WriteU64Words(data, o, (ulong)v); break;
                    case ulong v: WriteU64Words(data, o, v); break;
                    case LongIndex1D v: WriteU64Words(data, o, (ulong)v.X); break;
                    case LongIndex2D v:
                        WriteU64Words(data, o, (ulong)v.X);
                        if (o + 8 < data.Length) WriteU64Words(data, o + 8, (ulong)v.Y);
                        break;
                    case LongIndex3D v:
                        WriteU64Words(data, o, (ulong)v.X);
                        if (o + 8 < data.Length) WriteU64Words(data, o + 8, (ulong)v.Y);
                        if (o + 16 < data.Length) WriteU64Words(data, o + 16, (ulong)v.Z);
                        break;
                    case double v:
                        if (f64Emulation) System.Buffers.Binary.BinaryPrimitives.WriteDoubleLittleEndian(data.Slice(o, 8), v);
                        else WriteF32(data, o, (float)v);
                        break;
                    case global::ILGPU.Half v:
                        // raw f16 bits in the low 16 bits of the u32 slot (WGSL bitcast<vec2<f16>>(u32).x)
                        System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(data.Slice(o, 2), global::ILGPU.Interop.FloatAsInt(v));
                        break;
                    case byte v: WriteU32(data, o, v); break;
                    case bool v: WriteU32(data, o, v ? 1u : 0u); break;
                    case Index1D v: WriteI32(data, o, v.X); break;
                    case Index2D v:
                        WriteI32(data, o, v.X);
                        if (o + 4 < data.Length) WriteI32(data, o + 4, v.Y);
                        break;
                    case Index3D v:
                        WriteI32(data, o, v.X);
                        if (o + 4 < data.Length) WriteI32(data, o + 4, v.Y);
                        if (o + 8 < data.Length) WriteI32(data, o + 8, v.Z);
                        break;
                    default:
                        PackStructScalar(data, o, arg);
                        break;
                }
            }

            // View element offsets / counts, coalesce field offsets, user dimensions (see PackScalarsLegacy).
            data = all;
            foreach (var entry in manifest)
            {
                if (entry.IsExplicitIndex)
                {
                    // an explicit kernel's Index argument component, as passed (dispatchUserDim* carry it, see RunKernel)
                    WriteU32(data, entry.ByteOffset, entry.UserDimAxis switch { 1 => dispatchUserDimY, 2 => dispatchUserDimZ, WGSLKernelFunctionGenerator.GridXAxis => dispatchGridX, _ => dispatchUserDim });
                }
                else if (entry.IsUserDim)
                {
                    uint axisDim = entry.UserDimAxis switch { 1 => dispatchUserDimY, 2 => dispatchUserDimZ, WGSLKernelFunctionGenerator.GridXAxis => dispatchGridX, _ => dispatchUserDim };
                    WriteU32(data, entry.ByteOffset, axisDim > 0 ? axisDim : uint.MaxValue);
                }
                else if (entry.IsCoalesceFieldOffset)
                {
                    int slotOffset = 0;
                    if (coalesceFieldElementOffsets != null
                        && coalesceFieldElementOffsets.TryGetValue((entry.CoalesceBodyStructParamIndex, entry.CoalesceFieldIndex), out int co))
                        slotOffset = co;
                    WriteI32(data, entry.ByteOffset, slotOffset);
                }
                else if (entry.IsViewOffset)
                    WriteI32(data, entry.ByteOffset, viewElementOffsets.TryGetValue(entry.ViewBindingIndex, out int eo) ? eo : 0);
                else if (entry.IsViewCount)
                    WriteI32(data, entry.ByteOffset, viewElementCounts.TryGetValue(entry.ViewCountBindingIndex, out int ec) ? ec : 0);
            }
        }

        private static void WriteI32(Span<byte> d, int o, int v) => System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(d.Slice(o, 4), v);
        private static void WriteU32(Span<byte> d, int o, uint v) => System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(d.Slice(o, 4), v);
        private static void WriteF32(Span<byte> d, int o, float v) => System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(d.Slice(o, 4), v);
        /// <summary>Low word at <paramref name="o"/>, high word at o + 4 only if o + 4 is inside the array (the legacy rule).</summary>
        private static void WriteU64Words(Span<byte> d, int o, ulong v)
        {
            WriteU32(d, o, (uint)(v & 0xFFFFFFFFUL));
            if (o + 4 < d.Length) WriteU32(d, o + 4, (uint)(v >> 32));
        }

        /// <summary>The rare packed scalar that is a user struct or a capturing lambda's display class: field bytes, as
        /// the legacy packer serialized them (reflection - not on the hot path of any shipped kernel).</summary>
        [UnconditionalSuppressMessage("Trimming", "IL2075", Justification = global::ILGPU.Util.TrimmingAnnotations.StructureLayout)]
        private static void PackStructScalar(Span<byte> data, int byteOffset, object? arg)
        {
            if (arg == null) return;
            var t = arg.GetType();
            if (t.IsValueType)
            {
                int structSize = global::ILGPU.Interop.SizeOf(t);
                byte[] bytes = new byte[structSize];
                GetCopyStructMethod(t).Invoke(null, new object[] { arg, bytes });
                int copyLen = Math.Min(structSize, data.Length - byteOffset);
                bytes.AsSpan(0, copyLen).CopyTo(data.Slice(byteOffset));
            }
            else if (t.IsDefined(typeof(System.Runtime.CompilerServices.CompilerGeneratedAttribute), false))
            {
                var fields = t.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
                int localOffset = byteOffset;
                foreach (var f in fields)
                {
                    var val = f.GetValue(arg)!;
                    int fieldSize = global::ILGPU.Interop.SizeOf(f.FieldType);
                    var fieldBytes = new byte[fieldSize];
                    GetCopyStructMethod(f.FieldType).Invoke(null, new object[] { val, fieldBytes });
                    int copyLen = Math.Min(fieldSize, data.Length - localOffset);
                    fieldBytes.AsSpan(0, copyLen).CopyTo(data.Slice(localOffset));
                    localOffset += fieldSize;
                }
            }
            else throw new NotSupportedException($"Unsupported packed scalar type: {t}");
        }

        /// <summary>An ablation exit's cleanup: nothing was encoded, so the per-dispatch coalesce buffers die now.</summary>
        private static void DiagDestroyCoalesced(List<GPUBuffer>? buffers)
        {
            if (buffers == null) return;
            foreach (var b in buffers) { try { b.Destroy(); b.Dispose(); } catch { } }
            buffers.Clear();
        }

        /// <summary>The groups of a portion of a launch with locks (WGSLKernelFunctionGenerator.PortionsPrologue).</summary>
        private static uint GroupsPerPortion((int X, int Y, int Z) size) =>
            (uint)Math.Max(1, WGSLKernelFunctionGenerator.ThreadsPerPortion / (size.X * size.Y * size.Z));

        /// <summary>
        /// The first lock buffer of a launch: free locks, and behind them the count of the groups that have started, the groups
        /// of the launch in each dimension and those of a portion. A kernel with locks makes its group id of them
        /// (WGSLKernelFunctionGenerator.PortionsPrologue).
        /// </summary>
        private static byte[] WriteLaunchPortions((uint X, uint Y, uint Z) groups, (int X, int Y, int Z) size)
        {
            var bytes = new byte[256];
            var launch = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(bytes.AsSpan())[WGSLKernelFunctionGenerator.NumLocksPerParameter..];
            (launch[1], launch[2], launch[3], launch[4]) = (groups.X, groups.Y, groups.Z, GroupsPerPortion(size));
            return bytes;
        }

        /// <summary>The workgroup counts of a launch, folded where one dimension is over WebGPU's 65535. <paramref name="size"/>: the workgroup size the kernel
        /// was compiled with (64, 8 x 8 or 4 x 4 x 4, unless it was loaded with a group size of its own).</summary>
        private static (uint X, uint Y, uint Z) GetWorkgroupCounts(object dimension, (int X, int Y, int Z) size)
        {
            static uint Groups(long items, int size) => (uint)((items + size - 1) / size);
            uint workX = 1, workY = 1, workZ = 1;

            // Handle KernelConfig for explicit launches
            if (dimension is KernelConfig config)
            {
                workX = (uint)config.GridDim.X;
                workY = (uint)config.GridDim.Y;
                workZ = (uint)config.GridDim.Z;
                // More than 65535 groups in X: rows of 65535 along Z. The kernel makes one X of them again and its surplus groups, in
                // the last row, return at once (WGSLKernelFunctionGenerator.GridPrologue).
                const uint limit = WGSLKernelFunctionGenerator.MaxGroupsPerDimension;
                if (workX > limit)
                {
                    if (workZ != 1u)
                        throw new NotSupportedException(
                            $"WebGPU: a launch with a grid of {config.GridDim} groups. More than {limit} groups in X need a grid with Z = 1.");
                    workZ = (workX + limit - 1u) / limit;
                    workX = limit;
                }
            }
            else if (dimension is Index1D i1)
            {
                // WebGPU limits each dispatch dimension to 65535 workgroups.
                // For large 1D ranges (e.g. 14.7M elements → 229,954 workgroups),
                // spill into workY. The kernel's index formula accounts for this via
                // group_id.y * num_workgroups.x in WGSLKernelFunctionGenerator.
                uint totalWG = Groups(i1.X, size.X);
                if (totalWG > 65535u) { workX = 65535u; workY = (totalWG + 65534u) / 65535u; }
                else workX = totalWG;
            }
            else if (dimension is Index2D i2) { workX = Groups(i2.X, size.X); workY = Groups(i2.Y, size.Y); }
            else if (dimension is Index3D i3) { workX = Groups(i3.X, size.X); workY = Groups(i3.Y, size.Y); workZ = Groups(i3.Z, size.Z); }
            else if (dimension is LongIndex1D l1)
            {
                uint totalWG = Groups(l1.X, size.X);
                if (totalWG > 65535u) { workX = 65535u; workY = (totalWG + 65534u) / 65535u; }
                else workX = totalWG;
            }
            else if (dimension is LongIndex2D l2) { workX = Groups(l2.X, size.X); workY = Groups(l2.Y, size.Y); }
            else if (dimension is LongIndex3D l3) { workX = Groups(l3.X, size.X); workY = Groups(l3.Y, size.Y); workZ = Groups(l3.Z, size.Z); }
            // No layers, no threads. Z = 0 says that a launch goes out in portions (webgpuDispatchPlan.js "launch").
            return workZ == 0u ? (0u, 0u, 1u) : (workX, workY, workZ);
        }

        private static void LogDispatch(WebGPUAccelerator webGpuAccel, WebGPUStream webGpuStream, WebGPUCompiledKernel compiledKernel,
            object dimension, bool wasPatched, bool batchMode, uint workX, uint workY, uint workZ)
        {
            // Log dispatch for post-mortem debugging. Use the memoized compiled @workgroup_size
            // (or the patched GroupDim.X when this dispatch patched it) instead of a per-dispatch
            // full-WGSL regex.
            var dispatchKernelName = compiledKernel.MethodName;
            int dispatchWgSize = wasPatched
                ? ((KernelConfig)dimension).GroupDim.X
                : compiledKernel.CompiledWorkgroupSize.X;
            var log = _dispatchLog;
            if (log.Length > 0)
            {
                if (!batchMode || webGpuStream.BatchedDispatches <= 1) _dispatchLogTime = DateTime.UtcNow;
                log[_dispatchLogNext] = new LoggedDispatch
                {
                    Kernel = dispatchKernelName, GroupSize = dispatchWgSize, Bindings = compiledKernel.ExpectedBindingCount,
                    X = workX, Y = workY, Z = workZ, Patched = wasPatched, Time = _dispatchLogTime,
                };
                _dispatchLogNext = (_dispatchLogNext + 1) % log.Length;
                if (_dispatchLogCount < log.Length) _dispatchLogCount++;
            }
            if (batchMode && WebGPUBackend.EnableDispatchTimestamps && webGpuAccel.NativeAccelerator.HasTimestampQuery)
            {
                // reported by the kernel's method name; the pass label the JS side times is the pipeline label, the entry
                // point name (GetOrCreateComputeShader), kept to check the two lists line up
                webGpuAccel._timedDispatches.Add((dispatchKernelName, compiledKernel.EntryPoint?.Name ?? dispatchKernelName, dispatchWgSize, workX, workY, workZ));
                webGpuStream.NoteTimedDispatch();
            }
        }

        private static void SubmitAfterLargeFunctionArrays(WebGPUAccelerator webGpuAccel, WebGPUStream webGpuStream,
            WebGPUCompiledKernel compiledKernel, WebGPUDispatchPlan? capturePlan)
        {
            // WORKAROUND: https://github.com/LostBeard/SpawnDev.ILGPU/issues/10 (upstream crbug 585125915).
            // On NVIDIA, a kernel with large function-scope arrays followed by any other dispatch in the SAME
            // submit leaves the device to die on a later kernel (DXGI_ERROR_DEVICE_HUNG, measured on an RTX 4070).
            // Submit right after it (no wait) so nothing shares its submit; a captured plan gets the same
            // boundary at replay. See WebGPUBackend.NvidiaLargeFunctionArrayFlush. Remove when upstream is fixed.
            if (WebGPUBackend.NvidiaLargeFunctionArrayFlush
                && compiledKernel.FunctionArrayBytes > WebGPUBackend.NvidiaLargeFunctionArrayFlushBytes
                && webGpuAccel.IsNvidiaAdapter)
            {
                capturePlan?.MarkSubmitAfterLastDispatch();
                webGpuStream.FlushPending();
                webGpuAccel.LargeFunctionArrayFlushCount++;
            }
        }

        /// <summary>
        /// Executes a WebGPU kernel with the specified parameters.
        /// </summary>
        /// <param name="kernel">The kernel to execute.</param>
        /// <param name="stream">The accelerator stream (not used in WebGPU).</param>
        /// <param name="dimension">The launch dimensions.</param>
        /// <param name="args">The kernel arguments.</param>
        [UnconditionalSuppressMessage("Trimming", "IL2075", Justification = global::ILGPU.Util.TrimmingAnnotations.StructureLayout)]
        public static void RunKernel(Kernel kernel, AcceleratorStream stream, object dimension, object[] args)
        {
            if (DiagSkipRunKernel) return;   // DIAGNOSTIC ABLATION - see DiagSkipRunKernel
            var webGpuAccel = (WebGPUAccelerator)kernel.Accelerator;
            var nativeAccel = webGpuAccel.NativeAccelerator;

            if (webGpuAccel.IsDeviceLost)
                throw new InvalidOperationException("WebGPU device has been lost — cannot dispatch kernel.");
            if (LaunchExtent.IsEmpty(dimension))
                return;

            var webGpuKernel = (WebGPUKernel)kernel;
            var compiledKernel = webGpuKernel.CompiledKernel;

            // CPU-prologue profiling (gated; default OFF). Marks split the per-dispatch CPU build into
            // shader-resolve / arg-build / encode phases — see WebGPUBackend.ProfileCpu*Ms. ts0 = entry.
            bool _prof = WebGPUBackend.EnableDispatchProfiling;
            long _profTs0 = _prof ? System.Diagnostics.Stopwatch.GetTimestamp() : 0L;
            long _profAlloc0 = _prof ? GC.GetAllocatedBytesForCurrentThread() : 0L;
            long _profA1 = 0L, _profA2 = 0L, _profA3 = 0L;
            long _profTsShader = 0L, _profTsBind = 0L, _profTsArgs = 0L;

            if ((WebGPUBackend.DiagnosticFlags & WGSLDiagnostics.Dispatch) != 0)
            {
                WebGPUBackend.Log($"\n[WebGPU] ---- WGSL for dispatch ----");
                WebGPUBackend.Log(compiledKernel.WGSLSource);
                WebGPUBackend.Log("[WebGPU] ----------------------------\n");
            }

            // Build override constants for dynamic shared memory
            Dictionary<string, object>? overrideConstants = null;
            if (compiledKernel.HasDynamicSharedMemory && dimension is KernelConfig kernelConfig && kernelConfig.UsesDynamicSharedMemory)
            {
                overrideConstants = new Dictionary<string, object>();
                var sharedMemConfig = kernelConfig.SharedMemoryConfig;
                foreach (var overrideInfo in compiledKernel.DynamicSharedOverrides)
                {
                    // SharedMemoryConfig provides total bytes = NumElements * ElementSize
                    // The WGSL override sizes the array in elements of the declared type,
                    // so we need: total bytes / element size of the WGSL type
                    int numElements = sharedMemConfig.NumElements;
                    if (sharedMemConfig.ElementSize != overrideInfo.ElementSize && overrideInfo.ElementSize > 0)
                    {
                        // The element types may differ between C# request and WGSL declaration.
                        // Convert from bytes to elements of the WGSL type.
                        numElements = (sharedMemConfig.NumElements * sharedMemConfig.ElementSize) / overrideInfo.ElementSize;
                    }
                    overrideConstants[overrideInfo.ConstantName] = (double)numElements;
                    if (WebGPUBackend.VerboseLogging)
                        WebGPUBackend.Log($"[WebGPU-Debug] Dynamic shared memory override: {overrideInfo.ConstantName} = {numElements}");
                }
            }

            // Auto-grouped kernels: the user dimension for the WGSL range check. Packed into _scalar_params
            // slot 0 below (ScalarPackingEntry.IsUserDim) - it was an `override` constant, which compiled a new
            // pipeline per distinct dispatch size.
            // One extent PER AXIS (X, Y, Z): the WGSL range check tests each axis against its own extent. A 2D/3D
            // launch used to pack only the product X*Y(*Z) and the shader had no check at all, so threads past the
            // X extent of a rounded-up dispatch wrote into the next row (see WGSLKernelFunctionGenerator.UserDimSlotCount).
            uint dispatchUserDim = 0, dispatchUserDimY = 0, dispatchUserDimZ = 0;
            uint dispatchGridX = dimension is KernelConfig { GridDim: var grid } ? (uint)grid.X : 0;   // an explicit kernel's Grid.DimX slot
            if (!compiledKernel.EntryPoint.IsExplicitlyGrouped)
            {
                if (dimension is Index1D i1d) dispatchUserDim = (uint)i1d.X;
                else if (dimension is Index2D i2d) { dispatchUserDim = (uint)i2d.X; dispatchUserDimY = (uint)i2d.Y; }
                else if (dimension is Index3D i3d) { dispatchUserDim = (uint)i3d.X; dispatchUserDimY = (uint)i3d.Y; dispatchUserDimZ = (uint)i3d.Z; }
                else if (dimension is LongIndex1D l1d) dispatchUserDim = (uint)l1d.X;
                else if (dimension is LongIndex2D l2d) { dispatchUserDim = (uint)l2d.X; dispatchUserDimY = (uint)l2d.Y; }
                else if (dimension is LongIndex3D l3d) { dispatchUserDim = (uint)l3d.X; dispatchUserDimY = (uint)l3d.Y; dispatchUserDimZ = (uint)l3d.Z; }
            }
            else if (args.Length > 0)
            {
                // An explicitly grouped kernel has no user dimension; an Index1D/2D/3D first parameter is an ordinary
                // argument, packed into its ScalarPackingEntry.IsExplicitIndex slots from these (the binding layout keeps
                // skipping args[0], runtimeIndexSkip below).
                if (args[0] is Index1D e1) dispatchUserDim = (uint)e1.X;
                else if (args[0] is Index2D e2) { dispatchUserDim = (uint)e2.X; dispatchUserDimY = (uint)e2.Y; }
                else if (args[0] is Index3D e3) { dispatchUserDim = (uint)e3.X; dispatchUserDimY = (uint)e3.Y; dispatchUserDimZ = (uint)e3.Z; }
            }

            // For explicitly grouped kernels (KernelConfig), the dispatch's GroupDim
            // specifies the number of threads per workgroup. WebGPU bakes this into the
            // shader as @workgroup_size at compile time, but the ILGPU algorithm kernels
            // (RadixSort, Scan, etc.) choose GroupDim at runtime based on device limits.
            // If the compiled @workgroup_size doesn't match the dispatch's GroupDim, patch
            // the WGSL source so @workgroup_size and the const workgroup_size variable agree
            // with the actual dispatch dimensions. The shader cache handles deduplication.
            // ⚠️ The PATCHED SOURCE is built only when a shader has to be resolved (resolve-cache miss, or the
            // cache disabled). It used to be built on EVERY dispatch - a regex over the whole WGSL plus two full
            // string.Replace copies - even though the patched shader was then found in the resolve cache, whose
            // key already carries GroupDim. MEASURED 2026-09-30 on DAv2 Small 518: 49 of the 50 MiB a warm
            // forward allocated in RunKernel came from here (~104 KB per dispatch, three gen-2 GCs per forward),
            // and it was the whole "shader" phase of the dispatch profile. `wasPatched` needs no regex: the
            // memoized compiled size is parsed from the same attribute the patch rewrites.
            bool wasPatched = false;
            int reqX = 0, reqY = 0, reqZ = 0;
            if (dimension is KernelConfig kcWg)
            {
                reqX = kcWg.GroupDim.X;
                reqY = kcWg.GroupDim.Y;
                reqZ = kcWg.GroupDim.Z;
                var (compiledX, compiledY, compiledZ) = compiledKernel.CompiledWorkgroupSize;
                wasPatched = compiledX > 0 && (compiledX != reqX || compiledY != reqY || compiledZ != reqZ);
            }
            // (a kernel loaded without a KernelSpecialization matching the dispatch's GroupDim gets its WGSL patched;
            // PrecompileAsync resolves the same source through the same helper)
            // A rewrite is recorded (ShaderArtifactCache.NoteDispatchedGroupSize): the store keeps the group sizes a shader was
            // dispatched at, and the next visit's warm-up builds those pipelines too (Tuvok: most of ML's ~230 explicitly grouped
            // loads have no KernelSpecialization, and each rewritten size was built in the queue at its first dispatch).
            string ResolveSource()
            {
                if (!wasPatched) return compiledKernel.WGSLSource;
                ShaderArtifactCache.NoteDispatchedGroupSize(compiledKernel.WGSLSource, reqX, reqY, reqZ);
                return ResolveWorkgroupSource(compiledKernel, reqX, reqY, reqZ);
            }

            // Resolve the compute shader. The result is a pure function of (compiled kernel, dispatch
            // config), so cache it per (kernel identity + config signature) and skip GetOrCreateComputeShader
            // — and its O(WGSL-length) content-hash lookup — on re-dispatch (every high-dispatch workload).
            // The cached shader equals what GetOrCreateComputeShader(ResolveSource(), overrideConstants) would
            // return for this config (the key captures every resolution input — complete by construction).
            WebGPUComputeShader shader;
            if (WebGPUBackend.EnableShaderResolveCache)
            {
                var resolveKey = BuildShaderResolveKey(compiledKernel, dimension);
                if (webGpuKernel.LastShaderEpoch == webGpuAccel._shaderResolveEpoch && webGpuKernel.LastShaderKey.Equals(resolveKey))
                {
                    shader = webGpuKernel.LastShader!;
                    webGpuAccel._shaderResolveCacheHits++;
                }
                else
                {
                    var resolvedForKernel = webGpuAccel._shaderResolveCache.GetValue(compiledKernel, static _ => new());
                    if (resolvedForKernel.TryGetValue(resolveKey, out var cachedShader))
                    {
                        shader = cachedShader;
                        webGpuAccel._shaderResolveCacheHits++;
                    }
                    else
                    {
                        shader = nativeAccel.GetOrCreateComputeShader(ResolveSource(), "main", overrideConstants,
                            compiledKernel.EntryPoint?.Name, deferBuild: WebGPUBackend.DeferPipelineBuilds && webGpuAccel.RecordingPlan == null);
                        resolvedForKernel[resolveKey] = shader;
                        webGpuAccel._shaderResolveCacheMisses++;
                    }
                    webGpuKernel.LastShader = shader;
                    webGpuKernel.LastShaderKey = resolveKey;
                    webGpuKernel.LastShaderEpoch = webGpuAccel._shaderResolveEpoch;   // read after resolving, which can evict other shaders
                }
            }
            else
            {
                shader = nativeAccel.GetOrCreateComputeShader(ResolveSource(), "main", overrideConstants,
                    compiledKernel.EntryPoint?.Name, deferBuild: WebGPUBackend.DeferPipelineBuilds && webGpuAccel.RecordingPlan == null);
            }
            var device = nativeAccel.NativeDevice!;
            if (_prof) { _profTsShader = System.Diagnostics.Stopwatch.GetTimestamp(); _profA1 = GC.GetAllocatedBytesForCurrentThread(); } // end shader-resolve phase
            if (DiagRunKernelStopAfter == 1) return;   // DIAGNOSTIC ABLATION - see DiagRunKernelStopAfter

            // A launch with a known argument layout, 1D views and plain scalars: its batch record is written straight from the arguments.
            // Everything else, and every launch with something irregular, goes on below (see WebGPUDirectLaunch).
            if (WebGPUBackend.DirectLaunch && WebGPUBackend.ReuseArgumentLayout && !WebGPUBackend.VerifyScalarPacking
                && compiledKernel.ArgumentLayout is { Direct: { } direct } known
                && !WebGPUBackend.VerboseLogging && DiagRunKernelStopAfter == 0
                && !WebGPUBackend.EnableBindGroupCaching && webGpuAccel.RecordingPlan == null && known.Matches(args))
            {
                var directStream = stream as WebGPUStream ?? (WebGPUStream)webGpuAccel.DefaultStream;
                if (directStream.BatchingAvailable)
                {
                    directStream.EnsureNoOpenEncoder();
                    directStream.EnsureTimingMode(WebGPUBackend.EnableDispatchTimestamps && webGpuAccel.NativeAccelerator.HasTimestampQuery);
                    var (groupsX, groupsY, groupsZ) = GetWorkgroupCounts(dimension, compiledKernel.CompiledWorkgroupSize);
                    if (directStream.TryDirectDispatch(direct, args, shader.BatchPipelineRef, shader.BatchLayoutRef,
                        dispatchUserDim, dispatchUserDimY, dispatchUserDimZ, dispatchGridX, groupsX, groupsY, groupsZ))
                    {
                        if (_prof) { _profTsArgs = System.Diagnostics.Stopwatch.GetTimestamp(); _profA3 = GC.GetAllocatedBytesForCurrentThread(); }
                        webGpuAccel._argumentLayoutReuses++;
                        webGpuAccel._directLaunches++;
                        directStream.IncrementPassCount();
                        LogDispatch(webGpuAccel, directStream, compiledKernel, dimension, wasPatched, true, groupsX, groupsY, groupsZ);
                        SubmitAfterLargeFunctionArrays(webGpuAccel, directStream, compiledKernel, null);
                        if (_prof)
                        {
                            double ms = 1000.0 / System.Diagnostics.Stopwatch.Frequency;
                            long end = System.Diagnostics.Stopwatch.GetTimestamp(), allocated = GC.GetAllocatedBytesForCurrentThread();
                            WebGPUBackend.ProfileCpuShaderResolveMs += (_profTsShader - _profTs0) * ms;
                            WebGPUBackend.ProfileCpuArgBuildMs += (_profTsArgs - _profTsShader) * ms;
                            WebGPUBackend.ProfileCpuArgsSplitMs[1] += (_profTsArgs - _profTsShader) * ms;
                            WebGPUBackend.ProfileCpuEncodeMs += (end - _profTsArgs) * ms;
                            WebGPUBackend.ProfileCpuDispatchCount++;
                            WebGPUBackend.ProfileCpuAllocBytes += allocated - _profAlloc0;
                            WebGPUBackend.ProfileCpuAllocByPhase[0] += _profA1 - _profAlloc0;
                            WebGPUBackend.ProfileCpuAllocByPhase[1] += _profA3 - _profA1;
                            WebGPUBackend.ProfileCpuAllocByPhase[3] += allocated - _profA3;
                        }
                        return;
                    }
                }
            }

            // Track scalar buffers for pool return (reuse list to avoid per-frame allocation)
            _reusableScalarReturnList ??= new List<GPUBuffer>();
            _reusableScalarReturnList.Clear();
            var scalarBuffersToReturn = _reusableScalarReturnList;

            // Coalesced storage buffers allocated this dispatch (one per CoalesceGroup).
            // Declared at this scope so the catch + finally blocks can clean up on error.
            List<GPUBuffer>? coalescedBuffersToDestroyAfterDispatch = null;

            try
            {
                int currentBindingIndex = 0;
                _reusableEntryList ??= new List<GPUBindGroupEntry>();
                _reusableEntryList.Clear();
                var entries = _reusableEntryList;

                // Track element offsets per binding index for view offset packing.
                // When binding at offset=0 for sub-views, the element offset needs
                // to be packed into the scalar buffer so the WGSL can read it.
                _reusableViewElementOffsets ??= new BindingIntMap();
                _reusableViewElementOffsets.Clear();
                var viewElementOffsets = _reusableViewElementOffsets;
                // For packed-struct views, the element COUNT is also sent to the GPU since
                // arrayLength() returns CPU-allocation-size/4, not the logical element count.
                _reusableViewElementCounts ??= new BindingIntMap();
                _reusableViewElementCounts.Clear();
                var viewElementCounts = _reusableViewElementCounts;

                // Build a lookup of packed scalar params by their args-array index.
                // ScalarPackingManifest stores IR param.Index (0-based, includes implicit index param).
                // The WGSL generator (KernelParamOffset) always skips param 0 if it's an Index type,
                // regardless of KernelConfig grouping. We must replicate this logic here.
                //
                // For auto-grouped kernels: KernelIndexParameterOffset=1, args excludes Index
                // For stream kernels with Index: KernelIndexParameterOffset=0, args INCLUDES Index
                // But the WGSL generator skips Index param in both cases (KernelParamOffset=1).
                //
                // So we need a "runtime skip" count to align args[] with WGSL bindings.
                int kernelParamOffset = compiledKernel.EntryPoint.KernelIndexParameterOffset;
                var paramTypes = compiledKernel.EntryPoint.Parameters;

                // Detect if args[0] is a short Index type that should be skipped for bindings.
                // This happens with explicitly grouped stream kernels where KernelIndexParameterOffset=0
                // but the WGSL generator still skips the Index param (mapped to global_id.x).
                // Note: LongIndex types are NOT skipped — they are data counts for grid-stride kernels.
                int runtimeIndexSkip = 0;
                if (kernelParamOffset == 0 && paramTypes.Count > 0)
                {
                    var first = paramTypes[0];
                    if (first == typeof(Index1D) || first == typeof(Index2D) || first == typeof(Index3D))
                        runtimeIndexSkip = 1;
                }

                // The effective offset for mapping IR param indices to args[] indices:
                // effectiveOffset = kernelParamOffset + runtimeIndexSkip
                // For auto-grouped: effectiveOffset = 1 + 0 = 1
                // For stream with Index: effectiveOffset = 0 + 1 = 1
                // For stream without Index: effectiveOffset = 0 + 0 = 0
                int effectiveOffset = kernelParamOffset + runtimeIndexSkip;

                // --- PRE-EXPAND: Flatten body structs in args[] ---
                // IGridStrideKernelBody implementations (e.g. InitializerImplementation, ReductionImplementation)
                // contain IArrayView fields. The ILGPU compiler inlines these structs into separate IR
                // parameters, so the WGSL generator creates one binding per field. We must match this
                // at runtime by expanding the args array to replace each body struct with its fields.
                //
                // We also build argsToEffectiveOffset: for each original args[i], the starting index
                // in effectiveArgs where args[i]'s contribution begins. This lets Phase 2 (scalar packing)
                // correctly look up scalar values from effectiveArgs using IR param indices.
                _reusableExpandedArgs ??= new List<object?>();
                _reusableExpandedArgs.Clear();
                var expandedArgs = _reusableExpandedArgs;
                // A kernel without struct arguments has the same argument layout at every launch: the one its first launch
                // worked out below is kept on the compiled kernel (WebGPUArgumentLayout). VerifyScalarPacking works it out
                // again every time and compares.
                var layout = WebGPUBackend.ReuseArgumentLayout ? compiledKernel.ArgumentLayout : null;
                bool layoutMatches = layout != null && layout.Matches(args);
                bool layoutHit = layoutMatches && !WebGPUBackend.VerifyScalarPacking;
                bool anySplit = false;   // an argument was split into its fields: field f of args[i] is at argsToEffectiveOffset[i] + f
                // argsToEffectiveOffset[i] = index in effectiveArgs where args[i] starts
                var argsToEffectiveOffset = layoutHit ? layout!.ArgsToEffectiveOffset : new int[args.Length];
                if (layoutHit) { expandedArgs.AddRange(args); webGpuAccel._argumentLayoutReuses++; }
                else for (int i = 0; i < args.Length; i++)
                {
                    argsToEffectiveOffset[i] = expandedArgs.Count;
                    var a = args[i];
                    if (a != null && SplitsIntoFields(a.GetType(), effectiveOffset == 0))
                    {
                        if (WebGPUBackend.VerboseLogging)
                            WebGPUBackend.Log($"[WebGPU-Debug] Pre-expand: Flattening body struct {a.GetType().Name} at args[{i}]");
                        SpawnDev.ILGPU.CodeGen.KernelArgumentFields.AddValues(a, expandedArgs);
                        anySplit = true;
                    }
                    else
                    {
                        expandedArgs.Add(a);
                    }
                }
                // Use expandedArgs list directly as indexable span to avoid ToArray()
                var effectiveArgsCount = expandedArgs.Count;

                // ── BIND-GROUP CACHE (opt-in: WebGPUBackend.EnableBindGroupCaching) ──────────
                // For fixed-shape re-feed the same kernel re-dispatches over the same buffers
                // every step. Reuse the GPUBindGroup keyed on (pipeline + data-buffer bindings)
                // instead of recreating + disposing it per dispatch (the per-step GPU floor).
                // v1 excludes coalesce + i64-spinlock kernels (their per-dispatch buffers
                // complicate ownership) - they fall back to the uncached path. A cached entry
                // owns a stable scalar buffer whose 256B contents are rewritten each hit (a bind
                // group binds buffers, not their contents). Cache lives on the owning accelerator.
                bool bgUseCache = WebGPUBackend.EnableBindGroupCaching
                    && !compiledKernel.HasCoalesceGroups
                    && !compiledKernel.HasI64Spinlocks;
                BindGroupCacheKey bgCacheKey = default;
                bool bgCacheHit = false;
                // Recur-only: a miss caches only if this signature was seen before (2nd+ sighting).
                // True on a hit or a recurring miss; false on a first-sight miss or when caching is off.
                bool bgWillCache = bgUseCache;
                BindGroupCacheEntry? bgCachedEntry = null;
                GPUBuffer? bgOwnedScalarBuffer = null;
                // Record-batch mode (WebGPUBackend.EnableDispatchBatching): everything this dispatch sends to the
                // queue - scalar uploads, coalesce copies, the pass - becomes a record, submitted in one crossing.
                // Not under capture (the plan records real bind groups) or bind-group caching (the cache owns them).
                var batchStream = stream as WebGPUStream ?? (WebGPUStream)webGpuAccel.DefaultStream;
                bool batchMode = !bgUseCache && webGpuAccel.RecordingPlan == null && batchStream.BatchingAvailable;
                // The stream holds either a record batch or a legacy encoder, never both: switching submits the
                // open one, so submission order stays dispatch order.
                if (batchMode)
                {
                    batchStream.EnsureNoOpenEncoder();
                    // a batch is timed on the GPU entirely or not at all (the JS side times every dispatch of a timed
                    // batch): when EnableDispatchTimestamps changed since the batch's dispatches, submit them first
                    batchStream.EnsureTimingMode(WebGPUBackend.EnableDispatchTimestamps && webGpuAccel.NativeAccelerator.HasTimestampQuery);
                }
                else batchStream.EnsureNoBatch();
                // The scalar bytes written into bgOwnedScalarBuffer, carried out of the packing block so the
                // cache store below can record them on the entry (see BindGroupCacheEntry.ScalarBytes).
                byte[]? packedDataForCache = null;
                List<GPUBuffer>? bgOwnedLockBuffers = null;
                if (bgUseCache)
                {
                    var bgKeyBindings = new List<BindGroupBinding>(expandedArgs.Count);
                    for (int bi = 0; bi < expandedArgs.Count; bi++)
                    {
                        if (expandedArgs[bi] is IArrayView bav)
                        {
                            var bcontig = bav as IContiguousArrayView;
                            if (bcontig == null)
                            {
                                var brc = GetOrCreateReflectionCache(bav.GetType());
                                bcontig = (brc.BaseViewProperty != null ? brc.BaseViewProperty.GetValue(bav) : bav) as IContiguousArrayView;
                            }
                            if (bcontig?.Buffer != null)
                                bgKeyBindings.Add(new BindGroupBinding(
                                    (uint)bi, bcontig.Buffer,
                                    (ulong)bcontig.IndexInBytes, (ulong)bcontig.LengthInBytes));
                        }
                    }
                    bgCacheKey = new BindGroupCacheKey(shader, bgKeyBindings.ToArray());
                    bgCacheHit = webGpuAccel._bindGroupCache.TryGetValue(bgCacheKey, out bgCachedEntry);
                    if (!bgCacheHit)
                        // Recur-only: cache a signature only on its 2nd+ sighting. First sight ->
                        // record the key (cheap, no GPU resources) and take the throwaway path so a
                        // one-shot dispatch never parks a live bind group in the cache. Add() returns
                        // false when the key was already present (i.e. this is a recurring signature).
                        bgWillCache = !webGpuAccel._bindGroupSeen.Add(bgCacheKey);
                }

                // The fields of split arguments that are no views: numbers (packed below when the shader has a slot for them) and
                // fields without a value. None of them is a binding.
                _reusableBodyStructScalarSet ??= new HashSet<int>();
                if (_reusableBodyStructScalarSet.Count != 0) _reusableBodyStructScalarSet.Clear();
                var allBodyStructScalarEffectiveIdxSet = _reusableBodyStructScalarSet;
                if (anySplit) for (int i = 0; i < args.Length; i++)
                {
                    int start = argsToEffectiveOffset[i], end = i + 1 < args.Length ? argsToEffectiveOffset[i + 1] : effectiveArgsCount;
                    if (args[i] == null || !SplitsIntoFields(args[i].GetType(), effectiveOffset == 0)) continue;
                    for (int j = start; j < end; j++)
                        if (expandedArgs[j] is not IArrayView) allBodyStructScalarEffectiveIdxSet.Add(j);
                }

                // ── COALESCE PROCESSING ──────────────────────────────────────
                // For kernels whose raw binding count would exceed maxStorageBuffersPerShaderStage,
                // the codegen groups same-type body-struct ArrayView fields into shared bindings.
                // At dispatch time we allocate ONE GPU buffer per group, GPU→GPU copy each member's
                // data into it at running offsets, and bind the coalesced buffer ONCE to the leader's
                // binding slot. Non-leader members are skipped in Phase 1; their per-field element
                // offset is written to _scalar_params via IsCoalesceFieldOffset entries in Phase 2.
                //
                // The coalesced buffer is created fresh per dispatch and destroyed after submission.
                // Caching across dispatches when struct-field identity is stable is a future optimization.
                Dictionary<int, GPUBuffer>? coalesceLeaderEffArgsToBuffer = null;
                HashSet<int>? coalesceNonLeaderSkipSet = null;
                Dictionary<(int paramIdx, int fieldIdx), int>? coalesceFieldElementOffsets = null;
                if (compiledKernel.HasCoalesceGroups)
                {
                    coalesceLeaderEffArgsToBuffer = new Dictionary<int, GPUBuffer>();
                    coalesceNonLeaderSkipSet = new HashSet<int>();
                    coalesceFieldElementOffsets = new Dictionary<(int, int), int>();
                    coalescedBuffersToDestroyAfterDispatch = new List<GPUBuffer>();

                    foreach (var group in compiledKernel.CoalesceManifest)
                    {
                        // Build the per-member effective-args index list. Two paths:
                        //   A) IsDirectParam=false (body-struct):   IR field index → expandedArgs[baseEff + fieldIdx]
                        //   B) IsDirectParam=true  (direct-param):  IR param index → expandedArgs[argsToEffectiveOffset[paramIdx - kernelParamOffset]]
                        // After this prelude both paths flow through the same memberInfos list and
                        // the same buffer-allocation + GPU→GPU copy + scalar-offset record loop.
                        var memberInfos = new List<(int fieldIdx, int effArgsIdx, IContiguousArrayView contig, ulong lengthBytes, long elementCount)>();
                        if (group.IsDirectParam)
                        {
                            foreach (int paramIdx in group.MemberDirectParamIndices)
                            {
                                int dpArgsIdx = paramIdx - kernelParamOffset;
                                if (dpArgsIdx < 0 || dpArgsIdx >= args.Length)
                                    throw new InvalidOperationException(
                                        $"[WebGPU-Coalesce] Direct-param index {paramIdx} (kernelParamOffset={kernelParamOffset}) maps to args[{dpArgsIdx}] which is out of range.");
                                int effIdx = argsToEffectiveOffset[dpArgsIdx];
                                if (effIdx < 0 || effIdx >= effectiveArgsCount)
                                    throw new InvalidOperationException(
                                        $"[WebGPU-Coalesce] Direct-param {paramIdx} maps to expandedArgs[{effIdx}] which is out of range.");
                                var memberArg = expandedArgs[effIdx];
                                IArrayView? memberView = memberArg as IArrayView;
                                if (memberView == null && memberArg != null)
                                {
                                    var rc = GetOrCreateReflectionCache(memberArg.GetType());
                                    if (rc.BaseViewProperty != null)
                                        memberView = rc.BaseViewProperty.GetValue(memberArg) as IArrayView;
                                }
                                if (memberView == null)
                                    throw new InvalidOperationException(
                                        $"[WebGPU-Coalesce] Direct-param {paramIdx} is not an IArrayView at expandedArgs[{effIdx}] (got {memberArg?.GetType().Name ?? "null"}).");
                                var contig = memberView as IContiguousArrayView;
                                if (contig == null)
                                {
                                    var vc = GetOrCreateReflectionCache(memberView.GetType());
                                    contig = (vc.BaseViewProperty != null ? vc.BaseViewProperty.GetValue(memberView) : memberView) as IContiguousArrayView;
                                }
                                if (contig == null)
                                    throw new InvalidOperationException(
                                        $"[WebGPU-Coalesce] Direct-param {paramIdx} is not a contiguous view (group {group.BindingName}).");

                                // For direct-param groups we use the IR param index in the fieldIdx slot
                                // — IsCoalesceFieldOffset entries with CoalesceFieldIndex=-1 indicate
                                // direct-param mode, and CoalesceBodyStructParamIndex carries paramIdx.
                                memberInfos.Add((paramIdx, effIdx, contig, (ulong)contig.LengthInBytes, contig.Length));
                            }
                        }
                        else
                        {
                            int bsArgsIdx = group.BodyStructParamIndex - kernelParamOffset;
                            if (bsArgsIdx < 0 || bsArgsIdx >= args.Length)
                                throw new InvalidOperationException(
                                    $"[WebGPU-Coalesce] Body-struct param index {group.BodyStructParamIndex} (kernelParamOffset={kernelParamOffset}) maps to args[{bsArgsIdx}] which is out of range.");
                            int baseEffArgsIdx = argsToEffectiveOffset[bsArgsIdx];

                            // Field N of the struct is value N behind its start (KernelArgumentFields).
                            foreach (int fieldIdx in group.MemberFieldIndices)
                            {
                                int effIdx = baseEffArgsIdx + fieldIdx;
                                if (effIdx < 0 || effIdx >= effectiveArgsCount)
                                    throw new InvalidOperationException(
                                        $"[WebGPU-Coalesce] Member field {fieldIdx} of body-struct param {group.BodyStructParamIndex} maps to expandedArgs[{effIdx}] which is out of range.");
                                var memberArg = expandedArgs[effIdx];
                                IArrayView? memberView = memberArg as IArrayView;
                                if (memberView == null && memberArg != null)
                                {
                                    var rc = GetOrCreateReflectionCache(memberArg.GetType());
                                    if (rc.BaseViewProperty != null)
                                        memberView = rc.BaseViewProperty.GetValue(memberArg) as IArrayView;
                                }
                                if (memberView == null)
                                    throw new InvalidOperationException(
                                        $"[WebGPU-Coalesce] Member field {fieldIdx} of body-struct param {group.BodyStructParamIndex} is not an IArrayView at expandedArgs[{effIdx}] (got {memberArg?.GetType().Name ?? "null"}).");
                                var contig = memberView as IContiguousArrayView;
                                if (contig == null)
                                {
                                    var vc = GetOrCreateReflectionCache(memberView.GetType());
                                    contig = (vc.BaseViewProperty != null ? vc.BaseViewProperty.GetValue(memberView) : memberView) as IContiguousArrayView;
                                }
                                if (contig == null)
                                    throw new InvalidOperationException(
                                        $"[WebGPU-Coalesce] Member field {fieldIdx} is not a contiguous view (group {group.BindingName}).");

                                memberInfos.Add((fieldIdx, effIdx, contig, (ulong)contig.LengthInBytes, contig.Length));
                            }
                        }

                        // Sum total bytes (4-byte aligned). All members share one element type so
                        // element-stride is uniform within the group.
                        ulong totalBytes = 0;
                        foreach (var m in memberInfos) totalBytes += (ulong)WebGPUAlignment.AlignTo4((long)m.lengthBytes);
                        if (totalBytes == 0) totalBytes = 4; // never bind a zero-size buffer

                        var coalescedBuffer = device.CreateBuffer(new GPUBufferDescriptor
                        {
                            Label = $"Coalesce-{group.BindingName}",
                            Size = totalBytes,
                            Usage = GPUBufferUsage.Storage | GPUBufferUsage.CopyDst | GPUBufferUsage.CopySrc,
                            MappedAtCreation = false,
                        });
                        coalescedBuffersToDestroyAfterDispatch.Add(coalescedBuffer);

                        // GPU→GPU copy each member's data into the coalesced buffer at running offset.
                        // Run on a dedicated command encoder + immediate submit so the data is in
                        // place before the compute pass that follows on the main encoder.
                        // 🔴 The gather goes on THIS stream, ahead of the pass that reads it: a record in batch mode,
                        // the stream's own encoder otherwise. It used to be a separate encoder submitted on the
                        // spot, which executes BEFORE every dispatch still pending in the stream's encoder - so a
                        // member produced by one of those read its previous contents.
                        var copyEnc = batchMode ? null : batchStream.GetOrCreateEncoder();
                        ulong runningByteOffset = 0;
                        // Element offset is per-u32-slot for the WGSL access expression
                        //   coalesced_binding[scalar_params[ViewOffsetSlot] + idx * stride]
                        // The codegen's emit applies the stride multiplier inside `_base_idx`, so the
                        // offset value we send is the raw u32-slot offset for direct (stride=1) bindings
                        // and the *element* offset for emu_64 (stride=2) bindings — matching the
                        // _base_idx formula `i32(_scalar_params[voSlot]) + i32(offset) * 2;` in
                        // LoadElementAddress for emu_64 body-struct fields.
                        // Both reduce to: u32-slot offset for unitary types, element-count offset for emu_64.
                        // We compute both via element-count (group.ElementWordsPerSlot already stored).
                        long runningElementCount = 0; // counted in the group's logical element units
                        foreach (var m in memberInfos)
                        {
                            ulong copySize = 0;
                            if (m.lengthBytes > 0)   // an empty view may have no buffer at all
                            {
                                var srcMemory = (WebGPUMemoryBuffer)m.contig.Buffer;
                                var srcBuffer = srcMemory.NativeBuffer.NativeBuffer!;
                                ulong srcByteOffset = (ulong)m.contig.IndexInBytes;
                                copySize = (ulong)WebGPUAlignment.AlignTo4((long)m.lengthBytes);
                                // Clamp to actual source buffer length (some buffers are 4-byte padded already).
                                ulong srcBufferSize = (ulong)WebGPUAlignment.AlignTo4(srcMemory.LengthInBytes);
                                if (srcByteOffset + copySize > srcBufferSize)
                                    copySize = srcBufferSize - srcByteOffset;
                                if (copyEnc != null) copyEnc.CopyBufferToBuffer(srcBuffer, srcByteOffset, coalescedBuffer, runningByteOffset, copySize);
                                else batchStream.BatchCopy(srcBuffer, srcByteOffset, coalescedBuffer, runningByteOffset, copySize);
                                // Dispatch-plan capture: the coalesce gather reads tensor data that is
                                // recomputed on every replay - the copy must re-run in captured order.
                                webGpuAccel.RecordingPlan?.RecordCopy(srcBuffer, srcByteOffset, coalescedBuffer, runningByteOffset, copySize);
                            }

                            // Per-field offset within coalesced buffer, expressed in u32 slots.
                            //
                            // The codegen's LEA for body-struct view fields emits one of:
                            //   non-emu (stride=1):  &binding[i32(_scalar_params[voSlot]) + offsetExpr]
                            //   emu_64  (stride=2):  base_idx = i32(_scalar_params[voSlot]) + i32(offsetExpr) * 2
                            //                        binding[base_idx], binding[base_idx + 1]
                            //
                            // In both cases _scalar_params[voSlot] is the U32 SLOT OFFSET where this
                            // field's data starts in the coalesced array<u32>/array<i32>/array<f32>.
                            // So the value we send is simply byteOffset / 4 — the stride multiplier
                            // is applied inside the WGSL via offsetExpr * stride for emu_64 reads.
                            // Per-member offset value depends on the group's element type:
                            //   non-sub-word (i32/u32/f32/emu_64 / body-struct):
                            //     u32-slot offset = runningByteOffset / 4. The WGSL formula
                            //     `binding[u32SlotOffset + i]` (i32/u32/f32) or
                            //     `binding[u32SlotOffset + i*2]` (emu_64) gives the correct
                            //     u32-word index for element i.
                            //   sub-word (Int8/UInt8/Int16/UInt16/Float16):
                            //     ELEMENT-count offset = runningByteOffset / SubWordElementByteSize.
                            //     The sub-word Load formula `binding[(u32(elemIdx)/elemsPerWord)]`
                            //     consumes the element index directly; storing element offset means
                            //     elemIdx = elementOffset + i is the global element index in the
                            //     shared atomic<u32> array, and dividing by elemsPerWord (=4 for
                            //     1-byte elements, =2 for 2-byte) gives the correct u32-word index.
                            int slotValue;
                            if (group.IsDirectParam && group.IsSubWord)
                            {
                                int elemBytes = group.SubWordElementByteSize > 0 ? group.SubWordElementByteSize : 1;
                                slotValue = (int)(runningByteOffset / (ulong)elemBytes);
                            }
                            else
                            {
                                slotValue = (int)(runningByteOffset / 4UL);
                            }
                            // Key the offsets dict to match what the codegen wrote into IsCoalesceFieldOffset
                            // entries (CoalesceBodyStructParamIndex, CoalesceFieldIndex):
                            //   body-struct: (BodyStructParamIndex, fieldIdx)  — m.fieldIdx is the IR field index
                            //   direct-param: (paramIdx, -1)                   — m.fieldIdx slot is reused for paramIdx
                            var offsetKey = group.IsDirectParam
                                ? (m.fieldIdx, -1)
                                : (group.BodyStructParamIndex, m.fieldIdx);
                            coalesceFieldElementOffsets[offsetKey] = slotValue;
                            // A member's OWN element count (the shared binding's arrayLength is the sum of all members): read by its
                            // count slot, keyed like the manifest entry: -(param + 1), for a struct field with its synthetic index.
                            int countKey = group.IsDirectParam ? m.fieldIdx : (group.BodyStructParamIndex + 1) * 1000 + m.fieldIdx;
                            viewElementCounts[-(countKey + 1)] = (int)m.elementCount;

                            runningByteOffset += copySize;
                            runningElementCount += m.elementCount;
                        }

                        // Mark members for Phase 1 routing: leader emits the coalesced binding;
                        // non-leaders are skipped entirely.
                        bool first = true;
                        foreach (var m in memberInfos)
                        {
                            if (first)
                            {
                                coalesceLeaderEffArgsToBuffer[m.effArgsIdx] = coalescedBuffer;
                                first = false;
                            }
                            else
                            {
                                coalesceNonLeaderSkipSet.Add(m.effArgsIdx);
                            }
                        }

                        if (WebGPUBackend.VerboseLogging)
                            WebGPUBackend.Log($"[WebGPU-Coalesce] Group '{group.BindingName}' bound {memberInfos.Count} fields → 1 binding ({totalBytes} bytes total)");
                    }
                }

                _reusablePackedScalarLookup ??= new Dictionary<int, ScalarPackingEntry>();
                if (_reusablePackedScalarLookup.Count != 0) _reusablePackedScalarLookup.Clear();
                var packedScalarLookup = layoutHit ? layout!.PackedScalars : _reusablePackedScalarLookup;   // only read below
                if (!layoutHit && compiledKernel.HasScalarPacking)
                {
                    foreach (var entry in compiledKernel.ScalarPackingManifest)
                    {
                        if (entry.ParamIndex >= 1000)
                        {
                            // the start and the length of a view field are written with the views
                            if (entry.IsViewOffset || entry.IsViewCount || entry.IsCoalesceFieldOffset) continue;

                            // field f of a split argument: ParamIndex = (IR parameter index + 1) * 1000 + f, never below 1000
                            int structArgsIdx = entry.ParamIndex / 1000 - 1 - kernelParamOffset;
                            if (structArgsIdx < 0 || structArgsIdx >= args.Length)
                                throw new InvalidOperationException(
                                    $"[WebGPU] Kernel '{compiledKernel.Name}' packs a field of argument {structArgsIdx}, but has {args.Length} arguments.");
                            packedScalarLookup[argsToEffectiveOffset[structArgsIdx] + entry.ParamIndex % 1000] = entry;
                        }
                        else
                        {
                            // Regular param: map IR param index to effectiveArgs index
                            // Skip IsViewOffset / IsViewCount / IsCoalesceFieldOffset entries — they're
                            // metadata for view bindings (offset/count/coalesced-member-offset), not
                            // C# scalar args. Adding them to packedScalarLookup would cause Phase 2's
                            // scalar fill to try to serialize the underlying ArrayView arg as a struct
                            // (CopyStructToBytes fails: ArrayView has pointer fields).
                            if (entry.IsViewOffset || entry.IsViewCount || entry.IsCoalesceFieldOffset || entry.IsUserDim || entry.IsExplicitIndex) continue;
                            // Use argsToEffectiveOffset to map past body-struct expansion. Each body
                            // struct param consumes its IR slot (1 args index) but its FIELDS occupy
                            // multiple expandedArgs slots. So a trailing scalar at args[N] is actually
                            // at expandedArgs[argsToEffectiveOffset[N]], not at expandedArgs[N].
                            // Without this lookup, scaleA in a kernel like
                            //   (Index1D, BodyStructF, BodyStructI, float scaleA, float scaleB, int mode)
                            // reads from inside the first body struct's expanded user-scalar fields.
                            int argsIdx = entry.ParamIndex - kernelParamOffset;
                            if (argsIdx < 0 || argsIdx >= argsToEffectiveOffset.Length) continue;
                            int effectiveArgsIdx = argsToEffectiveOffset[argsIdx];
                            if (effectiveArgsIdx >= 0 && effectiveArgsIdx < effectiveArgsCount)
                                packedScalarLookup[effectiveArgsIdx] = entry;
                        }
                    }
                }

                if (!layoutHit && WebGPUBackend.ReuseArgumentLayout && !anySplit)
                {
                    if (layoutMatches) layout!.ThrowIfDifferent(packedScalarLookup, argsToEffectiveOffset, compiledKernel.Name);
                    else compiledKernel.ArgumentLayout = BuildArgumentLayout(webGpuAccel, compiledKernel, args, packedScalarLookup, argsToEffectiveOffset, runtimeIndexSkip);
                }

                long _profTsP1 = _prof ? System.Diagnostics.Stopwatch.GetTimestamp() : 0L;
                if (DiagRunKernelStopAfter == 4)   // DIAGNOSTIC ABLATION - see DiagRunKernelStopAfter
                {
                    DiagDestroyCoalesced(coalescedBuffersToDestroyAfterDispatch);
                    return;
                }
                // Reserve this dispatch's scalar-arena slots (every slot is a binding, so the binding count bounds them).
                // A flush here is clean: what this dispatch recorded so far (coalesce copies) is submitted in order, and
                // its pooled/coalesce buffers are only handed to the stream for release at the end of the dispatch.
                if (batchMode) batchStream.EnsureArenaRoom(Math.Max(compiledKernel.ExpectedBindingCount, effectiveArgsCount) + 1);
                ulong emptyViewBytes = 0;   // used of the buffer empty views are bound to
                // --- Phase 1: Emit bindings for non-packed params (views, structs, atomics) ---
                // effectiveArgs[] has body structs pre-expanded into their constituent fields.
                // Skip the index param (effectiveArgs[0..runtimeIndexSkip-1]) and packed scalars.
                for (int i = 0; i < effectiveArgsCount; i++)
                {
                    // Skip the Index type param at effectiveArgs[0] for explicitly grouped kernels
                    if (i < runtimeIndexSkip)
                        continue;

                    // Skip packed scalars — they'll be handled in Phase 2
                    if (layoutHit ? layout!.IsPackedScalar[i] : packedScalarLookup.ContainsKey(i))
                        continue;

                    // Skip body-struct non-view scalar fields that have no manifest entry.
                    // These are shader-local variables (e.g., ReducedValue in ReductionImplementation)
                    // that the WGSL handles internally — they don't correspond to GPU buffer bindings.
                    // Without this check, they'd create spurious bindings and shift the scalar
                    // pack buffer to the wrong binding index.
                    if (!layoutHit && allBodyStructScalarEffectiveIdxSet.Contains(i))
                        continue;

                    // Skip coalesce non-leader members entirely — leader emits the shared binding.
                    if (coalesceNonLeaderSkipSet != null && coalesceNonLeaderSkipSet.Contains(i))
                        continue;

                    // Coalesce LEADER: bind the COALESCED GPU BUFFER instead of the leader's
                    // individual buffer. The shared buffer was allocated and populated above.
                    if (coalesceLeaderEffArgsToBuffer != null && coalesceLeaderEffArgsToBuffer.TryGetValue(i, out var coalescedGpuBuffer))
                    {
                        ulong coalescedSize = coalescedGpuBuffer.Size > 0 ? coalescedGpuBuffer.Size : 4UL;
                        var coalescedResource = new GPUBufferBinding
                        {
                            Buffer = coalescedGpuBuffer,
                            Offset = 0,
                            Size = coalescedSize,
                        };
                        entries.Add(new GPUBindGroupEntry { Binding = (uint)currentBindingIndex, Resource = coalescedResource });
                        // Record element-offset = 0 for the leader (its data starts at the buffer head).
                        // Phase 2 IsCoalesceFieldOffset entries override this for non-leaders.
                        viewElementOffsets[currentBindingIndex] = 0;
                        currentBindingIndex++;
                        if (WebGPUBackend.VerboseLogging)
                            WebGPUBackend.Log($"[WebGPU-Coalesce] Bound coalesced buffer at binding {currentBindingIndex - 1} (size={coalescedSize})");
                        continue;
                    }

                    var arg = expandedArgs[i];

                    IArrayView? arrayView = arg as IArrayView;
                    int[] dims = Array.Empty<int>();
                    // Fast path for the 1D views that are nearly every argument: resolve the contiguous base view
                    // through a cached per-type delegate - no PropertyInfo.GetValue, no dimension extraction (a 1D
                    // view never has a stride buffer). See OneDViewAccessor.
                    Func<object, IContiguousArrayView>? oneD = layoutHit ? layout!.OneDAccessors[i]
                        : arg != null ? GetOneDViewAccessor(arg.GetType()) : null;
                    if (oneD != null)
                    {
                        arrayView = oneD(arg!);
                    }
                    else if (arg != null)
                    {
                        var argType = arg.GetType();
                        var argCache = GetOrCreateReflectionCache(argType);
                        if (arg is IArrayViewShape shape) dims = shape.GetShape(out _);

                        if (arrayView == null && argCache.BaseViewProperty != null)
                        {
                            arrayView = argCache.BaseViewProperty.GetValue(arg) as IArrayView;
                        }
                    }

                    GPUBufferBinding? resource = null;

                    if (arrayView != null)
                    {
                        var contiguous = arrayView as IContiguousArrayView;
                        if (contiguous == null)
                        {
                            var viewCache = GetOrCreateReflectionCache(arrayView.GetType());
                            contiguous = (viewCache.BaseViewProperty != null ? viewCache.BaseViewProperty.GetValue(arrayView) : arrayView) as IContiguousArrayView;
                        }

                        if (contiguous == null) throw new Exception($"Argument {i} is not a contiguous WebGPU buffer");

                        // An empty view needs a binding too (the shader declares one) and may have no buffer, or the same one as another
                        // argument, where any bytes of it would overlap that argument's: it gets bytes of its own.
                        if (contiguous.Length == 0)
                        {
                            var slot = webGpuAccel.EmptyViewSlot(ref emptyViewBytes, compiledKernel.ViewElementWordsAt(currentBindingIndex),
                                out ulong emptyOffset, out ulong emptySize);
                            resource = new GPUBufferBinding { Buffer = slot, Offset = emptyOffset, Size = emptySize };
                            viewElementOffsets[currentBindingIndex] = 0;
                            viewElementCounts[currentBindingIndex] = 0;
                        }
                        else
                        {
                            var nativeBuffer = contiguous.Buffer as WebGPUMemoryBuffer;
                            var wrapper = nativeBuffer!.NativeBuffer;
                            var gpuBuffer = wrapper.NativeBuffer;

                            // 🔴 NEVER HAND JS A NULL BUFFER. A disposed WebGPUBuffer returns null here, and
                            // binding it surfaces as an opaque DOM error - "Failed to execute
                            // 'createBindGroup' on 'GPUDevice': Failed to convert value to 'GPUBuffer'" -
                            // which names neither the buffer, the argument, nor the fact that the real problem
                            // is a USE-AFTER-DISPOSE. MEASURED 2026-09-04 on a 250-character ZipVoice
                            // utterance (2076 frames), inside the relative-position If's else branch. The
                            // label survives disposal precisely so this message can say which buffer it was.
                            if (gpuBuffer == null)
                                throw new InvalidOperationException(
                                    $"Argument {i} binds a DISPOSED WebGPU buffer "
                                    + $"({wrapper.Label ?? "(unlabeled)"}, disposed={wrapper.IsDisposed}, "
                                    + $"{contiguous.LengthInBytes} bytes at offset {contiguous.IndexInBytes}). "
                                    + "Something freed it while a dispatch still referenced it."
                                    + (wrapper.DestroyStack is { } ds
                                        ? $"\nIT WAS DISPOSED HERE:\n{ds}"
                                        : "\nSet WebGPUBackend.TraceBufferDestroy to this buffer's label "
                                          + "substring (e.g. \":4B\") and re-run to capture the destroy site."));

                            if (WebGPUBackend.VerboseLogging)
                                WebGPUBackend.Log($"[WebGPU-Debug] Arg {i}: Binding Buffer. Size={contiguous.LengthInBytes}, Offset={contiguous.IndexInBytes}");

                            // WebGPU requires storage buffer binding offsets to be aligned
                            // to minStorageBufferOffsetAlignment (256 bytes). ILGPU sub-views
                            // may have arbitrary element-aligned offsets (e.g., 4612 bytes).
                            //
                            // FIX: Round the byte offset DOWN to the nearest 256-byte boundary.
                            // The remainder (padding) becomes an element offset packed into
                            // _scalar_params so the WGSL reads the correct slice.
                            //
                            // This avoids aliasing: two sub-views of the same buffer at
                            // different 256-aligned positions get NON-OVERLAPPING binding ranges,
                            // satisfying WebGPU's writable storage buffer aliasing rules.
                            ulong rawOffset = (ulong)((long)contiguous.IndexInBytes);
                            ulong alignedOffset = rawOffset & ~(MinStorageBufferOffsetAlignment - 1);
                            // Elements that are not whole u32 words (byte, short, Half, the packed 4-bit types,
                            // a struct whose size is not a multiple of 4) get their shader offset in ELEMENTS.
                            // An element size that does not divide 256 (a 6-byte struct) also needs the binding
                            // start on a whole element: align to lcm(256, size), still 256-aligned.
                            int bitsPerElement;
                            if (layoutHit && oneD != null)
                            {
                                // the base view's type follows from the argument's type, which the layout has checked
                                bitsPerElement = layout!.BitsPerElement[i];
                                if (bitsPerElement == 0) layout.BitsPerElement[i] = bitsPerElement = BitsPerElementOf(contiguous);
                            }
                            else bitsPerElement = BitsPerElementOf(contiguous);
                            bool wholeWords = bitsPerElement % 32 == 0;
                            if (!wholeWords && bitsPerElement >= 8)
                            {
                                ulong elemBytes = (ulong)(bitsPerElement / 8);
                                ulong unit = MinStorageBufferOffsetAlignment * elemBytes / Gcd(MinStorageBufferOffsetAlignment, elemBytes);
                                alignedOffset = rawOffset - rawOffset % unit;
                            }
                            // Whole elements wider than a word (a 16-byte struct bound as vec4, a plain struct): the shader adds the offset to
                            // an ELEMENT index, so the binding must start a whole number of elements before the view. 256 is one for 8 or
                            // 16 bytes; a 12-byte element may need an earlier boundary.
                            int elementWords = compiledKernel.ViewElementWordsAt(currentBindingIndex);
                            ulong indexedBytes = (ulong)elementWords * 4UL;
                            for (int step = 0; elementWords > 1 && (rawOffset - alignedOffset) % indexedBytes != 0; step++)
                            {
                                if (alignedOffset < MinStorageBufferOffsetAlignment || step >= elementWords)
                                    throw new NotSupportedException(
                                        $"WebGPU: argument {i} is a view of {indexedBytes}-byte elements that starts at byte {rawOffset} of its buffer. " +
                                        $"The shader reads such an element as a whole, so the view must start on a multiple of {indexedBytes} bytes.");
                                alignedOffset -= MinStorageBufferOffsetAlignment;
                            }
                            ulong padding = rawOffset - alignedOffset;
                            ulong bindingSize = (ulong)WebGPUAlignment.AlignTo4((long)(padding + (ulong)contiguous.LengthInBytes));
                            // Clamp to actual GPU buffer size (which was allocated with AlignTo4)
                            ulong bufferSize = (ulong)Math.Max(4L, WebGPUAlignment.AlignTo4(nativeBuffer.LengthInBytes));
                            if (alignedOffset + bindingSize > bufferSize)
                                bindingSize = bufferSize - alignedOffset;

                            resource = new GPUBufferBinding
                            {
                                Buffer = gpuBuffer,
                                Offset = alignedOffset,
                                Size = bindingSize
                            };

                            // Record the u32 offset for this binding so Phase 2 can pack it.
                            // We store padding/4 (u32 units) rather than padding/elementSize (element units)
                            // because the WGSL formula is: base_idx = u32Offset + i * packed_stride
                            // This correctly handles packed structs where CPU element size != GPU packed size.
                            // For regular 4-byte views: u32Offset == elementOffset (no change in behavior).
                            // A view the shader indexes by whole wider elements (elementWords > 1) gets it in those elements: padding / 4
                            // made a float4 view at byte 192 read element 48 + i instead of 12 + i (Tuvok, 2026-12-22).
                            // For emu_f64/i64 (8-byte CPU, 2 u32s): formulas are mathematically equivalent.
                            // Sub-word views used to get padding / 4 too, which the shader adds to an ELEMENT
                            // index: a byte SubView(5) read from element 1 (SubWordView_SubViewAtOddOffset_*).
                            // For them the offset is exact from Index (IndexInBytes floors a 4-bit index).
                            int elementOffset = wholeWords
                                ? (int)(padding / indexedBytes)
                                : (int)(contiguous.Index - (long)(alignedOffset * 8UL / (ulong)bitsPerElement));
                            viewElementOffsets[currentBindingIndex] = elementOffset;
                            // Record the logical element count for packed-struct views.
                            // contiguous.Length gives the exact count regardless of CPU vs GPU element size.
                            viewElementCounts[currentBindingIndex] = (int)contiguous.Length;
                        
                            if (WebGPUBackend.VerboseLogging)
                                WebGPUBackend.Log($"[WebGPU-Debug] Arg {i}: rawOffset={rawOffset}, alignedOffset={alignedOffset}, padding={padding}, elemOffset={elementOffset}, bindingSize={bindingSize}");
                        }
                    }
                    else
                    {
                        // Non-packed, non-view param (struct scalar with own binding)
                        var size = 256;
                        byte[] bytes;

                        if (WebGPUBackend.VerboseLogging)
                            WebGPUBackend.Log($"[WebGPU-Debug] Arg {i}: Binding Struct Scalar. Value={arg}");

                        if (arg != null && arg.GetType().IsValueType)
                        {
                            Type argType = arg.GetType();

                            // Use Interop.SizeOf(Type) which handles generic structs via Unsafe.SizeOf<T>
                            // (Marshal.SizeOf fails on generic types like ReductionImplementation<T,S,R>).
                            int structSize = global::ILGPU.Interop.SizeOf(argType);
                            int paddedSize = (int)WebGPUAlignment.AlignTo4(structSize);
                            bytes = new byte[paddedSize];

                            // GCHandle.Alloc(Pinned) fails for boxed generic structs in Blazor WASM
                            // (ArgumentException_NotIsomorphic). Use our CopyStructToBytes<T> helper
                            // which uses MemoryMarshal.AsBytes — no GC pinning required.
                            GetCopyStructMethod(argType).Invoke(null, new object[] { arg, bytes });
                            if (WebGPUBackend.VerboseLogging)
                                WebGPUBackend.Log($"[WebGPU-Debug] Arg {i}: Struct scalar {argType.Name}, Size={structSize} bytes");
                        }
                        else if (arg != null && arg.GetType().IsDefined(
                            typeof(System.Runtime.CompilerServices.CompilerGeneratedAttribute), false))
                        {
                            // Capturing lambda display class — flatten fields
                            // like a struct for GPU buffer binding
                            var fields = arg.GetType().GetFields(
                                System.Reflection.BindingFlags.Instance |
                                System.Reflection.BindingFlags.Public |
                                System.Reflection.BindingFlags.NonPublic);
                            // each field where the IR's struct has it, at a multiple of its alignment
                            static int Aligned(int offset, Type field)
                            {
                                int alignment = SpawnDev.ILGPU.CodeGen.KernelArgumentFields.AlignmentOf(field);
                                return (offset + alignment - 1) / alignment * alignment;
                            }
                            int totalSize = 0;
                            foreach (var f in fields)
                                totalSize = Aligned(totalSize, f.FieldType) + global::ILGPU.Interop.SizeOf(f.FieldType);
                            int paddedSize = (int)WebGPUAlignment.AlignTo4(totalSize);
                            bytes = new byte[paddedSize];
                            int offset = 0;
                            foreach (var f in fields)
                            {
                                var val = f.GetValue(arg)!;
                                int fieldSize = global::ILGPU.Interop.SizeOf(f.FieldType);
                                var fieldBytes = new byte[fieldSize];
                                GetCopyStructMethod(f.FieldType).Invoke(
                                    null, new object[] { val, fieldBytes });
                                offset = Aligned(offset, f.FieldType);
                                Array.Copy(fieldBytes, 0, bytes, offset, fieldSize);
                                offset += fieldSize;
                            }
                            if (WebGPUBackend.VerboseLogging)
                                WebGPUBackend.Log($"[WebGPU-Debug] Arg {i}: Display class captures, Size={totalSize} bytes");
                        }
                        else throw new NotSupportedException($"Unsupported non-packed non-view argument type: {arg?.GetType()}");

                        // Struct scalars are declared `read` (Tint treats read_write loads as non-uniform): the read arena
                        // (see WebGPUBackend.BatchScalarArena), shared with the packed scalars, which are `read` too.
                        if (batchMode && batchStream.TryArenaSlot(false, bytes, bytes.Length, out var structSlot))
                            resource = structSlot;
                        else
                        {
                            var uBuffer = GetPooledScalarBuffer(device);
                            scalarBuffersToReturn.Add(uBuffer);
                            bgCacheHit = bgWillCache = false;       // a cached bind group has the buffer of the launch it was made for, with that launch's struct
                            if (batchMode) batchStream.BatchWrite(uBuffer, bytes);
                            else device.Queue.WriteBuffer(uBuffer, 0, bytes);
                            webGpuAccel.RecordingPlan?.NoteScalarUpload(uBuffer, bytes);
                            resource = new GPUBufferBinding { Buffer = uBuffer, Offset = 0, Size = (ulong)size };
                        }
                    }

                    entries.Add(new GPUBindGroupEntry { Binding = (uint)currentBindingIndex, Resource = resource! });
                    currentBindingIndex++;

                    if (dims.Length > 0)
                    {
                        if (WebGPUBackend.VerboseLogging)
                            WebGPUBackend.Log($"[WebGPU-Debug] Arg {i}: Binding Stride Buffer. Values=[{string.Join(", ", dims)}]");

                        var strideSize = 256;
                        var strideData = new int[dims.Length];
                        Array.Copy(dims, strideData, dims.Length);
                        var byteData = new byte[dims.Length * 4];
                        Buffer.BlockCopy(strideData, 0, byteData, 0, byteData.Length);

                        GPUBufferBinding strideBinding;
                        if (!(batchMode && batchStream.TryArenaSlot(false, byteData, byteData.Length, out strideBinding)))
                        {
                            var strideBuffer = GetPooledScalarBuffer(device);
                            scalarBuffersToReturn.Add(strideBuffer);
                            bgCacheHit = bgWillCache = false;       // the same with the dimensions: a view of the same memory can have others
                            if (batchMode) batchStream.BatchWrite(strideBuffer, byteData);
                            else device.Queue.WriteBuffer(strideBuffer, 0, byteData);
                            webGpuAccel.RecordingPlan?.NoteScalarUpload(strideBuffer, byteData);
                            strideBinding = new GPUBufferBinding { Buffer = strideBuffer, Offset = 0, Size = (ulong)strideSize };
                        }

                        entries.Add(new GPUBindGroupEntry { Binding = (uint)currentBindingIndex, Resource = strideBinding });
                        currentBindingIndex++;
                    }
                }

                long _profTsP2 = _prof ? System.Diagnostics.Stopwatch.GetTimestamp() : 0L;
                if (DiagRunKernelStopAfter == 5)   // DIAGNOSTIC ABLATION - see DiagRunKernelStopAfter
                {
                    DiagDestroyCoalesced(coalescedBuffersToDestroyAfterDispatch);
                    return;   // the finally returns the scalar buffers
                }
                // --- Phase 2: Pack all scalar args into single buffer ---
                if (compiledKernel.HasScalarPacking)
                {
                    var manifest = compiledKernel.ScalarPackingManifest;

                    // The scalar slots alone (min 4 bytes): the bound PackScalarsInto writes scalars against.
                    int totalBytes = compiledKernel.ScalarSlotByteLength;

                    // Final packed length (WebGPUCompiledKernel.PackedScalarByteLength): the scalar slots, grown to cover
                    // every view-offset / view-count / coalesce-offset word exactly as the per-entry growth here used to.
                    int packedLength = compiledKernel.PackedScalarByteLength;
                    // Batch mode copies the bytes into its arena at BatchWrite, so the array can be reused. The bind-group
                    // cache and dispatch-plan capture KEEP it (packedDataForCache / NoteScalarUpload): they get their own.
                    bool reusePacked = batchMode;
                    byte[] packedData = reusePacked ? RentPackedScratch(packedLength) : new byte[packedLength];
                    PackScalarsInto(packedData.AsSpan(0, packedLength), totalBytes, packedScalarLookup, expandedArgs, compiledKernel.ScalarPackingEntries,
                        webGpuAccel.Backend.EnableF64Emulation, viewElementOffsets, viewElementCounts,
                        coalesceFieldElementOffsets, dispatchUserDim, dispatchUserDimY, dispatchUserDimZ, dispatchGridX);
                    if (WebGPUBackend.VerifyScalarPacking)
                    {
                        var legacy = PackScalarsLegacy(totalBytes, packedScalarLookup, expandedArgs, manifest, webGpuAccel,
                            viewElementOffsets, viewElementCounts, coalesceFieldElementOffsets,
                            dispatchUserDim, dispatchUserDimY, dispatchUserDimZ, dispatchGridX);
                        if (legacy.Length != packedLength || !legacy.AsSpan().SequenceEqual(packedData.AsSpan(0, packedLength)))
                            throw new InvalidOperationException(
                                $"[WebGPU] scalar packing mismatch in kernel '{compiledKernel.Name}': legacy "
                                + $"{Convert.ToHexString(legacy)} vs new {Convert.ToHexString(packedData, 0, packedLength)}");
                    }

                    if (DiagRunKernelStopAfter == 6)
                    {
                        DiagDestroyCoalesced(coalescedBuffersToDestroyAfterDispatch);
                        return;   // DIAGNOSTIC ABLATION - see DiagRunKernelStopAfter
                    }
                    // Bind-group cache: a cached entry OWNS a stable scalar buffer whose contents
                    // we rewrite on each hit; otherwise use the normal per-dispatch pooled/fresh
                    // buffer. (A bind group binds buffers, not their contents.)
                    GPUBuffer packedBuffer;
                    GPUBufferBinding? packedSlot = null;
                    bool skipScalarWrite = false;
                    if (batchMode && batchStream.TryArenaSlot(false, packedData, packedLength, out var arenaSlot))
                    {
                        // Record batching never runs with the bind-group cache or capture (see batchMode).
                        packedSlot = arenaSlot;
                        packedBuffer = arenaSlot.Buffer!;
                        skipScalarWrite = true;
                    }
                    else if (bgCacheHit)
                    {
                        var hitEntry = bgCachedEntry!;
                        // (a) Same scalars as the buffer already holds -> reuse with NO write at all. Always
                        //     safe, whatever is in flight, and it is the common case for a fixed-shape graph
                        //     re-dispatching the same nodes with the same constants every pass.
                        if (hitEntry.ScalarBytes != null
                            && packedData.AsSpan().SequenceEqual(hitEntry.ScalarBytes))
                        {
                            packedBuffer = hitEntry.ScalarBuffer!;
                            skipScalarWrite = true;
                        }
                        // (b) Different scalars, but nothing has used this entry since the last submit, so
                        //     no recorded-and-unsubmitted dispatch can read the buffer -> rewriting is safe.
                        //     This is the fixed-shape decode loop (one dispatch, one Synchronize per step),
                        //     which is what the cache was built for and must keep.
                        else if (!hitEntry.UsedSinceFlush)
                        {
                            packedBuffer = hitEntry.ScalarBuffer!;
                            hitEntry.ScalarBytes = (byte[])packedData.Clone();
                        }
                        // (c) Different scalars AND the entry is already referenced by pending work.
                        //     Rewriting would corrupt that dispatch. Downgrade to a throwaway bind group for
                        //     this one dispatch; the entry is left intact and becomes usable again after the
                        //     next flush. bgWillCache is cleared so the store below cannot overwrite (and
                        //     leak) the live entry.
                        else
                        {
                            bgCacheHit = false;
                            bgWillCache = false;
                            packedBuffer = GetPooledScalarBuffer(device);
                            scalarBuffersToReturn.Add(packedBuffer);
                        }
                    }
                    else if (bgWillCache)
                        packedBuffer = bgOwnedScalarBuffer = CreateScalarBuffer(device);
                    else
                    {
                        packedBuffer = GetPooledScalarBuffer(device);
                        scalarBuffersToReturn.Add(packedBuffer);
                    }
                    if (!skipScalarWrite)
                    {
                        if (batchMode) batchStream.BatchWrite(packedBuffer, packedData, packedLength);
                        else device.Queue.WriteBuffer(packedBuffer, 0, packedData);
                    }
                    packedDataForCache = packedData;
                    // Snapshot the scalar upload for the dispatch plan's patch surface (attached to
                    // the Record() below; no-op unless the plan opted into snapshots).
                    webGpuAccel.RecordingPlan?.NoteScalarUpload(packedBuffer, packedData);

                    entries.Add(new GPUBindGroupEntry
                    {
                        Binding = (uint)currentBindingIndex,
                        Resource = packedSlot ?? new GPUBufferBinding { Buffer = packedBuffer, Offset = 0, Size = 256 }
                    });
                    currentBindingIndex++;

                    if (WebGPUBackend.VerboseLogging)
                        WebGPUBackend.Log($"[WebGPU-Debug] Packed {packedScalarLookup.Count} scalars into 1 buffer ({totalBytes} bytes used, binding {currentBindingIndex - 1})");
                }


                if (DiagRunKernelStopAfter is 6 or 7)
                {
                    DiagDestroyCoalesced(coalescedBuffersToDestroyAfterDispatch);
                    return;   // DIAGNOSTIC ABLATION - see DiagRunKernelStopAfter
                }
                // Allocate and bind spinlock buffers for i64 Min/Max/Exchange atomics
                if (compiledKernel.HasI64Spinlocks)
                {
                    byte[]? portions = WriteLaunchPortions(GetWorkgroupCounts(dimension, compiledKernel.CompiledWorkgroupSize), compiledKernel.CompiledWorkgroupSize);
                    foreach (var lockKey in compiledKernel.I64SpinlockParamIndices.OrderBy(k => k.ParamIdx).ThenBy(k => k.FieldIdx))
                    {
                        // Find the data buffer for this param to determine lock count
                        // Each i64 element = 2 u32s, so lock count = data buffer element count / 2
                        // Use a fixed size that covers any reasonable buffer
                        var lockBuffer = GetPooledScalarBuffer(device);
                        // Zero the lock buffer before dispatch (all locks start unlocked); the first one also has the launch's size
                        if (batchMode) batchStream.BatchWrite(lockBuffer, portions ?? new byte[256]);
                        else device.Queue.WriteBuffer(lockBuffer, 0, portions ?? new byte[256]);
                        portions = null;
                        scalarBuffersToReturn.Add(lockBuffer);
                        entries.Add(new GPUBindGroupEntry
                        {
                            Binding = (uint)currentBindingIndex,
                            Resource = new GPUBufferBinding { Buffer = lockBuffer, Offset = 0, Size = 256 }
                        });
                        currentBindingIndex++;
                    }
                }

                // Validate/fix entry count to match WGSL layout (avoids "binding index N not present" errors)
                int expectedCount = compiledKernel.ExpectedBindingCount;
                // When WGSL declares only 1 binding (the _scalar_params buffer) but the runtime
                // built 2 entries [view, scalar], the view was folded into _scalar_params at
                // compile time. Only apply this workaround when expectedCount confirms the
                // layout truly has 1 binding — otherwise we'd drop legitimate view bindings.
                bool applyScalarOnlyWorkaround = entries.Count == 2
                    && compiledKernel.HasScalarPacking
                    && expectedCount == 1;
                if (applyScalarOnlyWorkaround)
                {
                    // Layout expects 1 binding (scalar-only) but runtime built 2 [view, scalar].
                    // This happens when WGSL packs a view's offset into _scalar_params but omits
                    // the view buffer (e.g. certain body-struct or length-only cases). Use only
                    // the scalar buffer at binding 0.
                    var scalarEntry = entries[1]; // Phase 2 adds scalar buffer after Phase 1's views
                    entries.Clear();
                    entries.Add(new GPUBindGroupEntry { Binding = 0, Resource = scalarEntry.Resource });
                    if (WebGPUBackend.VerboseLogging)
                        WebGPUBackend.Log($"[WebGPU-BindGroup] Workaround: using scalar-only bindings for kernel '{compiledKernel.Name}'");
                }
                else if (expectedCount > 0 && entries.Count > expectedCount)
                {
                    // The WGSL binding count is the source of truth. The runtime may create
                    // extra entries (e.g. Phase 2 scalar buffer for ArrayView extents that the
                    // WGSL handles via arrayLength()). Trim to match the WGSL layout.
                    if (WebGPUBackend.VerboseLogging)
                    {
                        var kernelName = compiledKernel.Name ?? "unknown";
                        WebGPUBackend.Log($"[WebGPU-BindGroup] Trimming entries from {entries.Count} to {expectedCount} for kernel '{kernelName}' (HasScalarPacking={compiledKernel.HasScalarPacking})");
                    }
                    while (entries.Count > expectedCount)
                        entries.RemoveAt(entries.Count - 1);
                }
                else if (expectedCount > 0 && entries.Count < expectedCount)
                {
                    var kernelName = compiledKernel.Name ?? "unknown";
                    throw new InvalidOperationException(
                        $"[WebGPU] Bind group mismatch for kernel '{kernelName}': " +
                        $"layout expects {expectedCount} binding(s), but only {entries.Count} entries were built.");
                }

                // ── Binding count limit check ──────────────────────────────
                // Validate that the kernel's storage buffer binding count does not
                // exceed the device's maxStorageBuffersPerShaderStage limit.
                // Without this check, the pipeline silently fails and produces
                // cryptic "Invalid BindGroupLayout due to a previous error" messages.
                var maxBindings = webGpuAccel.MaxStorageBufferBindings;
                var finalBindingCount = entries.Count;
                if (finalBindingCount > maxBindings)
                {
                    var kernelName = compiledKernel.Name ?? "unknown";
                    // Background CheckShaderAsync for this dispatch's shader module is in
                    // flight. It will queue a "12 bindings exceeds 10" validation error
                    // via AddShaderError when it completes — but the caller has already
                    // received OUR exception below. If we don't consume that pending
                    // error here it will leak into the NEXT Synchronize call and surface
                    // there with a stale message, breaking unrelated tests (the rc.13
                    // ManyViews_11Views → ILGPUReduceHalfTest leak). Discard it on the
                    // background thread so this runtime exception is the ONLY one the
                    // caller sees from this dispatch.
                    var nativeAccelForDrain = webGpuAccel.NativeAccelerator;
                    _ = System.Threading.Tasks.Task.Run(async () =>
                    {
                        try
                        {
                            await nativeAccelForDrain.DrainShaderChecksAsync();
                            try { nativeAccelForDrain.ThrowIfGpuErrors(); } catch { /* swallow — caller already got our InvalidOperationException */ }
                        }
                        catch { }
                    });
                    throw new InvalidOperationException(
                        $"[WebGPU] Kernel '{kernelName}' requires {finalBindingCount} storage buffer bindings " +
                        $"but this device only supports {maxBindings} (maxStorageBuffersPerShaderStage). " +
                        $"Reduce the number of ArrayView parameters by combining related data into structs.");
                }

                if (WebGPUBackend.VerboseLogging)
                {
                    if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPU-BindGroup] Creating bind group with {entries.Count} entries (expected={expectedCount}) for kernel: {compiledKernel.Name}");
                    for (int ei = 0; ei < entries.Count; ei++)
                        WebGPUBackend.Log($"  entries[{ei}]: binding={entries[ei].Binding}");
                }

                if (DiagRunKernelStopAfter == 8)
                {
                    DiagDestroyCoalesced(coalescedBuffersToDestroyAfterDispatch);
                    return;   // DIAGNOSTIC ABLATION - see DiagRunKernelStopAfter
                }
                // ── WebGPU aliasing check ──────────────────────────────────
                // WebGPU forbids binding the same buffer region to multiple
                // read_write storage bindings in the same dispatch. This happens
                // when the caller passes the same ArrayView as two different
                // kernel parameters. Such a launch gets a variant of the shader
                // (WebGPUBindingAliases); where there is none, a clear error
                // instead of silently producing zeros.
                {
                    var entryArr = entries;
                    // The buffers first, once each: every pair is compared, and nearly all pairs are two different buffers.
                    int boundCount = entryArr.Count;
                    var bound = _reusableBoundBuffers;
                    if (bound == null || bound.Length < boundCount) _reusableBoundBuffers = bound = new GPUBuffer?[Math.Max(boundCount, 16)];
                    for (int ei = 0; ei < boundCount; ei++) bound[ei] = (entryArr[ei].Resource?.Value as GPUBufferBinding)?.Buffer;
                    bool aliased = false;
                    for (int ei = 0; ei < boundCount && !aliased; ei++)
                    {
                        var bufferA = bound[ei];
                        if (bufferA == null) continue;

                        for (int ej = ei + 1; ej < boundCount && !aliased; ej++)
                        {
                            if (!ReferenceEquals(bufferA, bound[ej])) continue;   // different GPU buffers
                            var bindA = (GPUBufferBinding)entryArr[ei].Resource!.Value!;
                            var bindB = (GPUBufferBinding)entryArr[ej].Resource!.Value!;

                            // Check for overlapping ranges
                            ulong startA = bindA.Offset ?? 0;
                            ulong endA = startA + (bindA.Size ?? 0);
                            ulong startB = bindB.Offset ?? 0;
                            ulong endB = startB + (bindB.Size ?? 0);

                            if (startA < endB && startB < endA)
                            {
                                var kernelName = compiledKernel.Name ?? "unknown";
                                if (WebGPUBindingAliases.Resolve(compiledKernel, entries, bound.AsSpan(0, boundCount)) is { } aliases)
                                {
                                    var variantKey = BuildShaderResolveKey(compiledKernel, dimension).WithAliases(aliases);
                                    var variants = webGpuAccel._shaderResolveCache.GetValue(compiledKernel, static _ => new());
                                    if (!variants.TryGetValue(variantKey, out var variant))
                                    {
                                        variant = nativeAccel.GetOrCreateComputeShader(WebGPUBindingAliases.Rewrite(ResolveSource(), aliases), "main", overrideConstants,
                                            compiledKernel.EntryPoint?.Name, deferBuild: WebGPUBackend.DeferPipelineBuilds && webGpuAccel.RecordingPlan == null, trim: false);
                                        variants[variantKey] = variant;
                                    }
                                    shader = variant;
                                    aliased = true;
                                    break;
                                }
                                Array.Clear(bound, 0, boundCount);
                                throw new InvalidOperationException(
                                    $"[WebGPU] Storage buffer aliasing detected in kernel '{kernelName}': " +
                                    $"binding {entryArr[ei].Binding} and binding {entryArr[ej].Binding} " +
                                    $"reference the same GPU buffer with overlapping ranges " +
                                    $"([{startA}..{endA}) and [{startB}..{endB})). " +
                                    $"WebGPU forbids binding the same buffer to multiple read_write storage slots. " +
                                    $"The same view may be passed for several parameters of one type, and overlapping views that the kernel only reads; " +
                                    $"use separate buffers for everything else.");
                            }
                        }
                    }
                    Array.Clear(bound, 0, boundCount);   // a disposed buffer must not stay reachable from here
                }

                if (_prof)
                {
                    _profTsBind = System.Diagnostics.Stopwatch.GetTimestamp(); _profA2 = GC.GetAllocatedBytesForCurrentThread();
                    double f = 1000.0 / System.Diagnostics.Stopwatch.Frequency;
                    WebGPUBackend.ProfileCpuArgsSplitMs[0] += (_profTsP1 - _profTsShader) * f;   // expand + manifest lookup
                    WebGPUBackend.ProfileCpuArgsSplitMs[1] += (_profTsP2 - _profTsP1) * f;       // view bindings
                    WebGPUBackend.ProfileCpuArgsSplitMs[2] += (_profTsBind - _profTsP2) * f;     // scalar pack + upload + checks
                } // end arg-prep phase, begin bind-group resolve
                if (DiagRunKernelStopAfter == 2)   // DIAGNOSTIC ABLATION - see DiagRunKernelStopAfter
                {
                    DiagDestroyCoalesced(coalescedBuffersToDestroyAfterDispatch);
                    return;   // the finally returns the scalar buffers
                }
                GPUBindGroup? bindGroup = null;
                if (batchMode)
                {
                    // The bind group is created JS-side at submit, from the records below.
                }
                else if (bgCacheHit)
                {
                    // Reuse the cached bind group; its owned scalar buffer was either left alone (identical
                    // scalars) or rewritten above only because nothing pending referenced it.
                    bindGroup = bgCachedEntry!.BindGroup;
                    // This dispatch is about to be RECORDED, not executed. Until the next submit the
                    // entry's scalar buffer must be treated as live.
                    bgCachedEntry.UsedSinceFlush = true;
                    webGpuAccel._bindGroupCacheHits++;
                }
                else
                {
                    var bindGroupDesc = new GPUBindGroupDescriptor
                    {
                        Layout = shader.BindGroupLayout!,
                        Entries = entries.ToArray()
                    };

                    // Split out the RAW CreateBindGroup call from the descriptor construction around it.
                    // The bind-group phase is the largest host cost of an uncaptured graph pass (2,467 ms
                    // of a 9,485 ms Kokoro pass on WebGPU, MEASURED 2026-09-15) and "bind group" names a
                    // phase, not a cause: descriptor + entries.ToArray() are .NET/interop object churn that
                    // could be pooled, while CreateBindGroup is a driver call that can only be avoided by
                    // caching it or issuing fewer dispatches. Those are completely different fixes.
                    long _profTsBgCreate = _prof ? System.Diagnostics.Stopwatch.GetTimestamp() : 0L;
                    bindGroup = device.CreateBindGroup(bindGroupDesc);
                    if (_prof)
                        WebGPUBackend.ProfileCpuBindGroupCreateMs +=
                            (System.Diagnostics.Stopwatch.GetTimestamp() - _profTsBgCreate)
                            * (1000.0 / System.Diagnostics.Stopwatch.Frequency);

                    // Count every active-cache miss for accurate hit-rate telemetry, but only STORE
                    // the group on a recurring signature (recur-only eviction) - a first-sight miss
                    // is thrown away (deferred-disposed below) so one-shot dispatches don't accumulate.
                    if (bgUseCache)
                        webGpuAccel._bindGroupCacheMisses++;
                    if (bgWillCache)
                    {
                        webGpuAccel._bindGroupCache[bgCacheKey] = new BindGroupCacheEntry
                        {
                            BindGroup = bindGroup,
                            ScalarBuffer = bgOwnedScalarBuffer,
                            LockBuffers = bgOwnedLockBuffers,
                            // Record what was just written into the owned buffer, so the NEXT sighting can
                            // recognise identical scalars and skip the write. Without this every hit would
                            // take the rewrite path and stay unsafe under batching.
                            ScalarBytes = bgOwnedScalarBuffer != null ? (byte[])packedDataForCache!.Clone() : null,
                            // The dispatch being recorded right now already references it.
                            UsedSinceFlush = true
                        };
                    }
                }

                var (workX, workY, workZ) = GetWorkgroupCounts(dimension, compiledKernel.CompiledWorkgroupSize);
                // What goes to WebGPU: the same, or all groups and those of a portion, with Z = 0 (webgpuDispatchPlan.js "launch")
                var (sendX, sendY, sendZ) = compiledKernel.HasI64Spinlocks
                    ? (checked(workX * workY * workZ), GroupsPerPortion(compiledKernel.CompiledWorkgroupSize), 0u)
                    : (workX, workY, workZ);

                if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPU] Dispatching: ({workX}, {workY}, {workZ})");

                if (_prof) { _profTsArgs = System.Diagnostics.Stopwatch.GetTimestamp(); _profA3 = GC.GetAllocatedBytesForCurrentThread(); } // end arg-build phase, begin encode

                if (DiagRunKernelStopAfter == 3)   // DIAGNOSTIC ABLATION - see DiagRunKernelStopAfter
                {
                    if (!bgWillCache && bindGroup != null) bindGroup.Dispose();
                    DiagDestroyCoalesced(coalescedBuffersToDestroyAfterDispatch);
                    return;   // the finally returns the scalar buffers
                }

                // Use the stream's shared encoder for batched submission
                var webGpuStream = batchStream;
                if (batchMode)
                {
                    webGpuStream.BatchDispatch(shader.BatchPipelineRef, shader.BatchLayoutRef, entries, sendX, sendY, sendZ);
                    if (WebGPUBackend.VerifyScalarPacking && WebGPUBackend.ReuseArgumentLayout && compiledKernel.ArgumentLayout?.Direct is { } checkedLaunch
                        && webGpuStream.CompareDirectDispatch(checkedLaunch, args, dispatchUserDim, dispatchUserDimY, dispatchUserDimZ, dispatchGridX, packedDataForCache, compiledKernel.Name))
                        webGpuAccel._directLaunchChecks++;
                }
                else
                {
                    var encoder = webGpuStream.GetOrCreateEncoder();
                    using var pass = encoder.BeginComputePass();
                    pass.SetPipeline(shader.Pipeline);
                    pass.SetBindGroup(0, bindGroup!);
                    if (sendZ != 0u) pass.DispatchWorkgroups(sendX, sendY, sendZ);
                    else for (uint left = sendX; left > 0u; left -= Math.Min(left, sendY)) pass.DispatchWorkgroups(Math.Min(left, sendY));
                    pass.End();
                }
                webGpuStream.IncrementPassCount();
                if (DiagRunKernelStopAfter == 9)   // DIAGNOSTIC ABLATION - recorded, but no log / deferral bookkeeping
                {
                    if (!bgWillCache && bindGroup != null) webGpuStream.DeferBindGroupDisposal(bindGroup);
                    if (coalescedBuffersToDestroyAfterDispatch != null)
                        foreach (var cBuf in coalescedBuffersToDestroyAfterDispatch) webGpuStream.DeferCoalesceBufferDestroy(cBuf);
                    foreach (var buffer in scalarBuffersToReturn) webGpuStream.DeferScalarReturn(buffer);
                    scalarBuffersToReturn.Clear();
                    coalescedBuffersToDestroyAfterDispatch?.Clear();
                    return;
                }

                LogDispatch(webGpuAccel, webGpuStream, compiledKernel, dimension, wasPatched, batchMode, workX, workY, workZ);

                // Dispatch-plan capture: record this dispatch for single-crossing replay. The JS plan
                // array holds the pipeline + bind group JS objects (keeping them alive independent of
                // the .NET wrapper disposal below), and the plan takes OWNERSHIP of this dispatch's
                // scalar/coalesced param buffers - returning a scalar buffer to the pool would let a
                // later dispatch overwrite it, and destroying a coalesce buffer would break replay.
                var capturePlan = webGpuAccel.RecordingPlan;
                if (capturePlan != null)
                {
                    capturePlan.Record(shader.Pipeline!, bindGroup!, sendX, sendY, sendZ);
                    capturePlan.RetainScalarBuffers(scalarBuffersToReturn);
                    if (coalescedBuffersToDestroyAfterDispatch != null)
                        capturePlan.RetainCoalesceBuffers(coalescedBuffersToDestroyAfterDispatch);
                }

                // Defer resource cleanup until the batch is flushed.
                // A bind group that went INTO the cache (a hit, or a recurring miss we just stored)
                // is owned by the cache - it outlives the flush, so don't defer-dispose it, and its
                // owned scalar buffer stays out of scalarBuffersToReturn. A first-sight miss under
                // recur-only caching was NOT stored, so it's a throwaway and must be deferred like
                // the uncached path.
                if (!bgWillCache && bindGroup != null)
                    webGpuStream.DeferBindGroupDisposal(bindGroup);
                foreach (var buffer in scalarBuffersToReturn)
                    webGpuStream.DeferScalarReturn(buffer);
                scalarBuffersToReturn.Clear();
                // Coalesced buffers are allocated fresh per dispatch (not pooled — sizes vary
                // widely with kernel parameter shape). Defer destruction until the batch is
                // flushed so the GPU has finished using them.
                if (coalescedBuffersToDestroyAfterDispatch != null)
                {
                    foreach (var cBuf in coalescedBuffersToDestroyAfterDispatch)
                        webGpuStream.DeferCoalesceBufferDestroy(cBuf);
                    coalescedBuffersToDestroyAfterDispatch.Clear();
                }

                SubmitAfterLargeFunctionArrays(webGpuAccel, webGpuStream, compiledKernel, capturePlan);

                // CPU-prologue profiling: record this dispatch's phase split (encode phase includes the
                // post-encode dispatch-record bookkeeping). Only reached on the success path.
                if (_prof)
                {
                    long _profTsEnd = System.Diagnostics.Stopwatch.GetTimestamp();
                    double _profF = 1000.0 / System.Diagnostics.Stopwatch.Frequency;
                    WebGPUBackend.ProfileCpuShaderResolveMs += (_profTsShader - _profTs0) * _profF;
                    WebGPUBackend.ProfileCpuArgBuildMs += (_profTsBind - _profTsShader) * _profF;
                    WebGPUBackend.ProfileCpuBindGroupMs += (_profTsArgs - _profTsBind) * _profF;
                    WebGPUBackend.ProfileCpuEncodeMs += (_profTsEnd - _profTsArgs) * _profF;
                    WebGPUBackend.ProfileCpuDispatchCount++;
                    long _profA4 = GC.GetAllocatedBytesForCurrentThread();
                    WebGPUBackend.ProfileCpuAllocBytes += _profA4 - _profAlloc0;
                    WebGPUBackend.ProfileCpuAllocByPhase[0] += _profA1 - _profAlloc0;
                    WebGPUBackend.ProfileCpuAllocByPhase[1] += _profA2 - _profA1;
                    WebGPUBackend.ProfileCpuAllocByPhase[2] += _profA3 - _profA2;
                    WebGPUBackend.ProfileCpuAllocByPhase[3] += _profA4 - _profA3;
                }
            }
            catch (Exception ex)
            {
                if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPU] Error running kernel: {ex}");
                // Error path: destroy coalesced buffers immediately to prevent leaks.
                if (coalescedBuffersToDestroyAfterDispatch != null)
                {
                    foreach (var cBuf in coalescedBuffersToDestroyAfterDispatch)
                    {
                        try { cBuf.Destroy(); cBuf.Dispose(); }
                        catch { /* swallow — already failing */ }
                    }
                    coalescedBuffersToDestroyAfterDispatch.Clear();
                }
                throw;
            }
            finally
            {
                // Return any scalar buffers not deferred (error path)
                foreach (var buffer in scalarBuffersToReturn)
                {
                    ReturnPooledScalarBuffer(buffer, device);
                }
            }
        }

        /// <summary>Allocates a <see cref="WebGPUMemoryBuffer"/>.</summary>
        /// <param name="length">Number of elements.</param>
        /// <param name="elementSize">Element size in bytes.</param>
        /// <param name="bitsPerElement">Bits per element for packed sub-byte types, or 0.</param>
        /// <returns>The new buffer.</returns>
        protected override MemoryBuffer AllocateRawInternal(long length, int elementSize, int bitsPerElement) => new WebGPUMemoryBuffer(this, length, elementSize, bitsPerElement);
        /// <summary>Creates a WebGPU accelerator stream (records and batches GPU commands).</summary>
        /// <returns>The new stream.</returns>
        protected override AcceleratorStream CreateStreamInternal() => new WebGPUStream(this);
        /// <summary>
        /// Always throws: synchronous <c>Synchronize()</c> is desktop-only. Use <see cref="SynchronizeAsync()"/> to wait,
        /// or <c>Flush()</c> to submit without waiting.
        /// </summary>
        /// <exception cref="NotSupportedException">Always.</exception>
        protected override void SynchronizeInternal() =>
            // Synchronous Synchronize() is DESKTOP-ONLY. On WebGPU (browser, single-threaded) the
            // device cannot be block-waited; the old behavior silently flushed WITHOUT waiting, which
            // read stale/empty data whenever a caller expected completion. Throw so the misuse is loud
            // instead of silently wrong — use `await SynchronizeAsync()` to wait for completion, or
            // `Flush()` to submit without waiting.
            throw new NotSupportedException(
                "Synchronous Synchronize() is desktop-only (CPU/CUDA/OpenCL). On WebGPU use " +
                "`await SynchronizeAsync()` to wait for GPU work, or `Flush()` to submit " +
                "without waiting — browser backends are async-only at the GPU boundary.");

        /// <summary>
        /// True: on WebGPU a device-to-device copy is DEFERRED - ordered after the kernels that produce the
        /// source, but not finished when the sync <c>CopyFrom</c>/<c>CopyTo</c> returns (the single browser thread
        /// cannot block). Sync device copies are correct here; <c>await CopyFromAsync(...)</c> is only an eager
        /// completion. See <see cref="Accelerator.RequiresAsyncDeviceCopy"/>.
        /// </summary>
        public override bool RequiresAsyncDeviceCopy => true;

        /// <summary>
        /// Real async drain. The synchronous <see cref="Accelerator.Synchronize"/> throws
        /// <see cref="NotSupportedException"/> on WebGPU; this submits pending work and awaits
        /// <c>queue.OnSubmittedWorkDone()</c> so submitted GPU work has actually
        /// finished before the caller reads results. Overrides the core default.
        /// </summary>
        public override Task SynchronizeAsync() =>
            WebGPUAcceleratorExtensions.SynchronizeAsync(this);

        /// <summary>No-op: WebGPU has no per-thread context to bind.</summary>
        protected override void OnBind() { }
        /// <summary>No-op: WebGPU has no per-thread context to unbind.</summary>
        protected override void OnUnbind() { }
        /// <summary>Releases this device's pooled scalar buffers, then disposes the native WebGPU accelerator.</summary>
        /// <param name="disposing">True when disposing managed resources; nothing is done otherwise.</param>
        protected override void DisposeAccelerator_SyncRoot(bool disposing)
        {
            if (!disposing) return;
            // Drop this device's scalar pool BEFORE the device goes away. Leaving it behind would
            // retain the GPUDevice wrapper as a dictionary key and park buffers that can never be
            // rented again (their device is gone).
            ReleaseScalarPool(NativeAccelerator.NativeDevice);
            if (_emptyViewBuffer != null) _outgrownEmptyViewBuffers.Add(_emptyViewBuffer);
            _emptyViewBuffer = null;
            foreach (var buffer in _outgrownEmptyViewBuffers)
            {
                try { buffer.Destroy(); buffer.Dispose(); } catch { /* device may already be gone */ }
            }
            _outgrownEmptyViewBuffers.Clear();
            NativeAccelerator.Dispose();
        }

        /// <summary>
        /// Bytes for an empty view of a launch: a view of length 0 is bound to a place of its own in a buffer nobody reads, of one
        /// element's size (WebGPU rejects a smaller binding). <paramref name="used"/> counts the bytes the launch has taken so far.
        /// </summary>
        internal GPUBuffer EmptyViewSlot(ref ulong used, int elementWords, out ulong offset, out ulong size)
        {
            size = (ulong)Math.Max(1, elementWords) * 4;
            offset = used;
            used += (size + MinStorageBufferOffsetAlignment - 1) & ~(MinStorageBufferOffsetAlignment - 1);
            if (_emptyViewBuffer == null || used > _emptyViewBufferBytes)
            {
                // A bind group or a plan may still hold the smaller one, so it stays
                if (_emptyViewBuffer != null) _outgrownEmptyViewBuffers.Add(_emptyViewBuffer);
                _emptyViewBufferBytes = Math.Max(4096UL, used * 2);
                _emptyViewBuffer = NativeAccelerator.NativeDevice!.CreateBuffer(new GPUBufferDescriptor
                {
                    Label = "EmptyViews",
                    Size = _emptyViewBufferBytes,
                    Usage = GPUBufferUsage.Storage,
                });
            }
            return _emptyViewBuffer;
        }
        private GPUBuffer? _emptyViewBuffer;
        private ulong _emptyViewBufferBytes;
        private readonly List<GPUBuffer> _outgrownEmptyViewBuffers = new();

        /// <summary>
        /// Destroys and forgets every pooled scalar buffer belonging to <paramref name="device"/>.
        /// </summary>
        internal static void ReleaseScalarPool(GPUDevice? device)
        {
            if (device == null || _scalarBufferPools == null) return;
            if (!_scalarBufferPools.Remove(device, out var pool)) return;
            foreach (var buf in pool)
            {
                try { buf.Destroy(); buf.Dispose(); } catch { /* device may already be gone */ }
            }
        }
        /// <summary>Accelerator extensions are not supported on WebGPU; returns <c>default</c>.</summary>
        /// <typeparam name="TExtension">The extension type.</typeparam>
        /// <typeparam name="TExtensionProvider">The extension provider type.</typeparam>
        /// <param name="provider">The extension provider (unused).</param>
        /// <returns><c>default</c>.</returns>
        public override TExtension CreateExtension<TExtension, TExtensionProvider>(TExtensionProvider provider) => default;
        /// <summary>Pinned memory as it is: a browser has no page locks, and a copy to the device has read the memory when it returns.</summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="ptr">The pinned host pointer.</param>
        /// <param name="numElements">The number of elements.</param>
        /// <returns>A scope that locks nothing.</returns>
        protected override PageLockScope<T> CreatePageLockFromPinnedInternal<T>(IntPtr ptr, long numElements) => new NullPageLockScope<T>(this, ptr, numElements);
        /// <summary>Returns a fixed group size of 64 (no occupancy calculation).</summary>
        /// <param name="kernel">The kernel.</param>
        /// <param name="dynamicSharedMemorySize">Dynamic shared memory size in bytes (unused).</param>
        /// <param name="maxGridSize">Maximum grid size (unused).</param>
        /// <param name="groupSize">Receives 64.</param>
        /// <returns>64.</returns>
        protected override int EstimateGroupSizeInternal(Kernel kernel, int dynamicSharedMemorySize, int maxGridSize, out int groupSize) { groupSize = 64; return 64; }
        /// <summary>Returns a fixed group size of 64 (no occupancy calculation).</summary>
        /// <param name="kernel">The kernel.</param>
        /// <param name="computeSharedMemorySize">Shared memory size callback (unused).</param>
        /// <param name="maxGridSize">Maximum grid size (unused).</param>
        /// <param name="groupSize">Receives 64.</param>
        /// <returns>64.</returns>
        protected override int EstimateGroupSizeInternal(Kernel kernel, Func<int, int> computeSharedMemorySize, int maxGridSize, out int groupSize) { groupSize = 64; return 64; }
        /// <summary>Returns 1; occupancy is not queried on WebGPU.</summary>
        /// <param name="kernel">The kernel.</param>
        /// <param name="groupSize">The group size (unused).</param>
        /// <param name="dynamicSharedMemorySize">Dynamic shared memory size in bytes (unused).</param>
        /// <returns>1.</returns>
        protected override int EstimateMaxActiveGroupsPerMultiprocessorInternal(Kernel kernel, int groupSize, int dynamicSharedMemorySize) => 1;
        /// <summary>No-op: WebGPU has no peer access.</summary>
        /// <param name="other">The other accelerator.</param>
        protected override void EnablePeerAccessInternal(Accelerator other) { }
        /// <summary>No-op: WebGPU has no peer access.</summary>
        /// <param name="other">The other accelerator.</param>
        protected override void DisablePeerAccessInternal(Accelerator other) { }
        /// <summary>Always false: WebGPU has no peer access.</summary>
        /// <param name="other">The other accelerator.</param>
        /// <returns>False.</returns>
        protected override bool CanAccessPeerInternal(Accelerator other) => false;

        /// <summary>
        /// Flush any pending batched kernel dispatches to the GPU.
        /// Call this after kernel sequences before consuming results externally.
        /// </summary>
        public void FlushPendingCommands()
        {
            // each stream takes itself off the list before it submits, also when the submit throws
            while (_streamsWithWork.Count > 0) _streamsWithWork[0].FlushPending();
        }

        // Eager dispatches timed on the GPU (WebGPUBackend.EnableDispatchTimestamps), in dispatch order: what the JS side
        // times per pass, zipped with this at DrainDispatchTimestampsAsync. Kernel name and group size are known here only.
        internal readonly List<(string Kernel, string Label, int GroupSize, uint X, uint Y, uint Z)> _timedDispatches = new();

        /// <summary>How many timed dispatches have left <see cref="_timedDispatches"/>: the number of its first one.</summary>
        private long _timedDispatchesTaken;

        private WebGPULaunchMeasurement? _launchMeasurement;

        /// <inheritdoc/>
        /// <remarks>
        /// Measures with <see cref="WebGPUBackend.EnableDispatchTimestamps"/>. Chrome rounds the times to 100 microseconds unless it runs with
        /// <c>--enable-webgpu-developer-features</c>. Launches replayed from a dispatch plan are not measured.
        /// </remarks>
        public override LaunchMeasurement MeasureLaunches()
        {
            if (!NativeAccelerator.HasTimestampQuery)
                throw new NotSupportedException("This WebGPU device cannot measure launches: it lacks the timestamp-query feature");
            return _launchMeasurement is null
                ? _launchMeasurement = new WebGPULaunchMeasurement(this)
                : throw new InvalidOperationException("The launches of this accelerator are being measured already");
        }

        /// <summary>Measures with the timestamps of <see cref="DrainDispatchTimestampsAsync"/>.</summary>
        private sealed class WebGPULaunchMeasurement : LaunchMeasurement
        {
            private readonly WebGPUAccelerator _accelerator;
            private readonly bool _wasEnabled;
            private readonly long _first;

            public WebGPULaunchMeasurement(WebGPUAccelerator accelerator)
            {
                _accelerator = accelerator;
                // Launches from before that nobody asked for are not of this measurement
                accelerator.FlushPendingCommands();
                _first = accelerator._timedDispatchesTaken + accelerator._timedDispatches.Count;
                _wasEnabled = WebGPUBackend.EnableDispatchTimestamps;
                WebGPUBackend.EnableDispatchTimestamps = true;
            }

            public override async Task<LaunchReport> TakeAsync()
            {
                var report = await _accelerator.DrainDispatchTimestampsAsync();
                if (report.Error != null)
                    throw new InvalidOperationException($"The launches could not be measured: {report.Error}");
                return new LaunchReport(report.Dispatches
                    .Skip((int)Math.Clamp(_first - report.First, 0, report.Dispatches.Count))
                    .Where(dispatch => dispatch.GpuNs >= 0)
                    .Select(dispatch => new MeasuredLaunch(
                        dispatch.Kernel,
                        new Index3D((int)dispatch.WorkgroupsX, (int)dispatch.WorkgroupsY, (int)dispatch.WorkgroupsZ),
                        new Index3D(dispatch.GroupSize, 1, 1),
                        TimeSpan.FromMicroseconds(dispatch.GpuNs / 1000)))
                    .ToList());
            }

            protected override void Dispose(bool disposing)
            {
                if (_accelerator._launchMeasurement != this) return;
                _accelerator._launchMeasurement = null;
                WebGPUBackend.EnableDispatchTimestamps = _wasEnabled;
            }
        }

        /// <summary>
        /// Submits pending work and returns the GPU timestamps of the eager dispatches timed since the last drain
        /// (<see cref="WebGPUBackend.EnableDispatchTimestamps"/>) whose timestamps have been read back, per dispatch (in
        /// dispatch order) and per kernel; the rest stay for the next drain.
        /// </summary>
        /// <param name="waitForPending">True: first wait for the readbacks of everything submitted up to this call (the GPU
        /// must reach it, which on a backlogged queue takes as long as the work ahead of it), never for work submitted while
        /// waiting. False: return at once with what has been read (a periodic drain during a long run).</param>
        public async Task<DispatchTimestampReport> DrainDispatchTimestampsAsync(bool waitForPending = true)
        {
            FlushPendingCommands();
            var device = NativeAccelerator.NativeDevice!;
            if (!NativeAccelerator.HasTimestampQuery)
            {
                _timedDispatches.Clear();
                return new DispatchTimestampReport { Supported = false, Error = "the device lacks the timestamp-query feature" };
            }
            await WebGPUDispatchPlan.TryLoadHelperAsync();
            var json = await SpawnDev.SpawnJS.SpawnJSRuntime.Instance.CallAsync<GPUDevice, bool, string>("ilgpuWebGPUPlan.drainTimestamps", device, waitForPending);
            using var doc = System.Text.Json.JsonDocument.Parse(json);
            var root = doc.RootElement;
            string? error = root.TryGetProperty("error", out var e) && e.ValueKind == System.Text.Json.JsonValueKind.String ? e.GetString() : null;
            var ns = root.GetProperty("ns");
            var labels = root.GetProperty("labels");
            int n = ns.GetArrayLength();
            // the returned passes are the oldest n timed dispatches; dispatches timed while the drain waited stay queued
            var meta = _timedDispatches;
            if (n > meta.Count)
                error = (error is null ? "" : error + "; ") + $"{n} timed passes but only {meta.Count} timed dispatches were recorded";
            var dispatches = new List<DispatchTimestamp>(Math.Min(n, meta.Count));
            var byKernel = new Dictionary<string, (int Count, double Total, double Max)>();
            double total = 0;
            int k = 0;
            foreach (var item in ns.EnumerateArray())
            {
                if (k >= meta.Count) break;
                var m = meta[k];
                double gpuNs = item.ValueKind == System.Text.Json.JsonValueKind.Number ? item.GetDouble() : -1;
                if (gpuNs < 0) gpuNs = -1;
                var label = labels[k].GetString();
                if (label != null && label != m.Label && error is null)
                    error = $"dispatch {k}: the pass label '{label}' is not the recorded kernel '{m.Label}'";
                dispatches.Add(new DispatchTimestamp(m.Kernel, m.GroupSize, m.X, m.Y, m.Z, gpuNs));
                if (gpuNs >= 0)
                {
                    total += gpuNs;
                    byKernel.TryGetValue(m.Kernel, out var acc);
                    byKernel[m.Kernel] = (acc.Count + 1, acc.Total + gpuNs, Math.Max(acc.Max, gpuNs));
                }
                k++;
            }
            long first = _timedDispatchesTaken;
            meta.RemoveRange(0, dispatches.Count);
            _timedDispatchesTaken += dispatches.Count;
            var kernels = byKernel.Select(p => new KernelGpuTime(p.Key, p.Value.Count, p.Value.Total, p.Value.Max))
                .OrderByDescending(x => x.TotalNs).ToList();
            return new DispatchTimestampReport { Supported = true, Dispatches = dispatches, Kernels = kernels, TotalGpuNs = total, Error = error, First = first };
        }

        // ── Dispatch-plan capture (the WebGPU twin of CUDA graph capture) ─────────────────────
        // Accelerator-wide slot: "a capture exists on this accelerator" (one at a time). It is NOT what
        // the dispatch/copy/clear/upload sites consult - they use RecordingPlan, which is scoped to the async
        // flow that called BeginDispatchCapture. ⚠️ Do not read _activeDispatchPlan at a record site: with a
        // video or audio loop dispatching concurrently, the accelerator-wide slot baked the OTHER loop's kernels
        // into the plan (Riker, AssistZ 2026-11-06: 280 recorded dispatches where a quiet capture gives 250) and
        // made the other loop's frame copy throw "cannot run while a WebGPU dispatch plan is recording".
        private WebGPUDispatchPlan? _activeDispatchPlan;

        /// <summary>
        /// The plan recording for the CURRENT async flow on this accelerator, or null. Other flows (a
        /// concurrent video/audio loop) see null and dispatch normally, batching included.
        /// </summary>
        internal WebGPUDispatchPlan? RecordingPlan
        {
            get
            {
                var plan = WebGPUDispatchPlan.Recording;
                return plan != null && ReferenceEquals(plan, _activeDispatchPlan) ? plan : null;
            }
        }

        /// <summary>
        /// The dispatch plan recording for the calling async flow, or null. Scoped like
        /// <see cref="BeginDispatchCapture"/>: a flow that did not begin the capture sees null even while
        /// another flow is recording.
        /// </summary>
        public WebGPUDispatchPlan? ActiveDispatchPlan => RecordingPlan;

        /// <summary>
        /// Keeps the WGSL of every kernel from now on, which <see cref="WebGPUDispatchPlan.MakeStoppableAsync"/> needs. Call it before the kernels
        /// are loaded: a plan with a kernel that was built earlier cannot be made stoppable. Off by default, as the sources of a large model's
        /// kernels take memory. It stays on for the life of the device.
        /// </summary>
        public async Task EnableStoppablePlansAsync()
        {
            await WebGPUDispatchPlan.LoadHelperAsync();
            var device = NativeAccelerator.NativeDevice
                ?? throw new InvalidOperationException("WebGPU device unavailable (lost or disposed).");
            SpawnDev.SpawnJS.SpawnJSRuntime.Instance.CallVoid("ilgpuWebGPUPlan.keepSources", device);
        }

        /// <summary>
        /// Starts recording every subsequent kernel dispatch (in addition to executing it normally)
        /// into a <see cref="WebGPUDispatchPlan"/> for later single-crossing replay. Capture is only
        /// valid under a stable-buffer regime at a fixed shape - see the plan's validity contract.
        /// Bind-group caching must be off (a cache-hit rewrites its owned scalar buffer, corrupting
        /// earlier plan entries).
        /// <para>
        /// The recording is scoped to the calling ASYNC FLOW (an <see cref="System.Threading.AsyncLocal{T}"/>):
        /// work this method's caller does after it - including across awaits, and in tasks it starts - is
        /// recorded; work from any other flow (a loop started before the capture) executes normally and is not
        /// recorded. Begin, the captured work and <see cref="EndDispatchCapture"/> must therefore run in one
        /// flow: calling this from inside an <c>async</c> helper does NOT carry the recording back to that
        /// helper's caller (an async method's AsyncLocal changes are undone when it returns), and the
        /// mismatched <see cref="EndDispatchCapture"/> then throws.
        /// </para>
        /// </summary>
        public WebGPUDispatchPlan BeginDispatchCapture()
        {
            if (_activeDispatchPlan != null)
                throw new InvalidOperationException("A dispatch capture is already active on this accelerator (one capture at a time).");
            if (WebGPUBackend.EnableBindGroupCaching)
                throw new InvalidOperationException(
                    "Dispatch capture requires WebGPUBackend.EnableBindGroupCaching = false: a bind-group " +
                    "cache hit rewrites its owned scalar buffer, which would retroactively corrupt earlier " +
                    "plan entries. Disable caching for the capture pass.");
            var plan = new WebGPUDispatchPlan(this);
            _activeDispatchPlan = plan;
            WebGPUDispatchPlan.SetRecordingForCurrentFlow(plan);
            return plan;
        }

        /// <summary>
        /// Stops recording and seals the active plan for replay. The caller owns the returned plan
        /// (dispose it to release its retained buffers). Must be called from the async flow that called
        /// <see cref="BeginDispatchCapture"/> (or a task it started); from any other flow the capture is
        /// discarded (disposed, the accelerator freed for the next capture) and this throws, because that
        /// plan recorded none of the caller's work.
        /// </summary>
        public WebGPUDispatchPlan EndDispatchCapture()
        {
            var plan = _activeDispatchPlan
                ?? throw new InvalidOperationException("No dispatch capture is active.");
            bool ownerFlow = ReferenceEquals(RecordingPlan, plan);
            _activeDispatchPlan = null;
            plan.IsSealed = true;
            // Clears only THIS flow's slot; a stale value left in another flow (the owner, when a child task
            // ended the capture) is inert: WebGPUDispatchPlan.Recording ignores a sealed plan.
            WebGPUDispatchPlan.SetRecordingForCurrentFlow(null);
            if (!ownerFlow)
            {
                plan.Dispose();
                throw new InvalidOperationException(
                    "EndDispatchCapture was called from an async flow that did not call BeginDispatchCapture, so the " +
                    "plan recorded none of this flow's work; it has been discarded. Call Begin, the captured work and " +
                    "End in one flow - not BeginDispatchCapture inside an async helper method (its AsyncLocal change " +
                    "is undone when the helper returns).");
            }
            return plan;
        }

        /// <summary>
        /// Records a <c>clearBuffer</c> command on the given stream's encoder,
        /// zeroing a region of a GPU buffer.  Unlike <c>Queue.WriteBuffer</c>,
        /// this goes through the command encoder pipeline and gets proper
        /// implicit barriers with adjacent compute passes.
        /// </summary>
        /// <summary>
        /// Records a GPU-&gt;GPU <c>copyBufferToBuffer</c> on the given stream, ordered with the dispatches around
        /// it: a record in the plain-dispatch batch, or the stream's own encoder otherwise.
        /// </summary>
        /// <remarks>
        /// A device copy used to flush the stream and submit its OWN one-copy command buffer. Correct, but every
        /// copy cut the batch in two: MEASURED 2026-09-30, 55 of the 133 submits of a DAv2 Small 518 forward.
        /// </remarks>
        /// <summary>
        /// Records a small host upload into the plain-dispatch batch, in order (see WebGPUStream.BatchUpload).
        /// False when batching is not the open form of pending work, a plan is recording (an upload cannot be
        /// replayed and must stay visible to the plan's host-write census), or the upload is too large/unaligned.
        /// </summary>
        internal bool TryBatchUpload(AcceleratorStream stream, GPUBuffer buffer, long byteOffset, IntPtr src, int length)
        {
            var webGpuStream = stream as WebGPUStream ?? (WebGPUStream)DefaultStream;
            return RecordingPlan == null && webGpuStream.BatchingActive
                && webGpuStream.BatchUpload(buffer, byteOffset, src, length);
        }

        internal void RecordCopyBuffer(AcceleratorStream stream, GPUBuffer src, ulong srcOffset, GPUBuffer dst, ulong dstOffset, ulong size)
        {
            var webGpuStream = stream as WebGPUStream ?? (WebGPUStream)DefaultStream;
            if (webGpuStream.BatchingActive)
                webGpuStream.BatchCopy(src, srcOffset, dst, dstOffset, size);
            else
                webGpuStream.GetOrCreateEncoder().CopyBufferToBuffer(src, srcOffset, dst, dstOffset, size);
            // Dispatch-plan capture: device copies during a forward (Concat assembly, cache writes) move data
            // recomputed by earlier replayed dispatches - a replay must re-run them.
            RecordingPlan?.RecordCopy(src, srcOffset, dst, dstOffset, size);
        }

        internal void RecordClearBuffer(AcceleratorStream stream, GPUBuffer buffer, ulong offset, ulong size)
        {
            var webGpuStream = stream as WebGPUStream ?? (WebGPUStream)DefaultStream;
            if (webGpuStream.BatchingActive)
            {
                webGpuStream.BatchClear(buffer, offset, size);
                return;
            }
            var encoder = webGpuStream.GetOrCreateEncoder();
            encoder.ClearBuffer(buffer, offset, size);
            // Dispatch-plan capture: a replay must re-zero this region or kernels read stale data.
            RecordingPlan?.RecordClear(buffer, offset, size);
        }

        /// <summary>
        /// Wraps an externally-owned <see cref="GPUBuffer"/> as an ILGPU <see cref="ArrayView{T}"/>.
        /// The buffer is NOT owned — it will not be destroyed when the returned view is no longer used.
        /// <para>
        /// Use this to pass an external GPU buffer (e.g. from ONNX Runtime Web) directly to ILGPU kernels
        /// without copying data. Both the external buffer and this accelerator must share the same GPUDevice.
        /// </para>
        /// </summary>
        /// <typeparam name="T">The element type to interpret the buffer as.</typeparam>
        /// <param name="externalBuffer">The externally-owned GPU buffer to wrap.</param>
        /// <param name="elementCount">Number of elements of type <typeparamref name="T"/> in the buffer.</param>
        /// <returns>
        /// An <see cref="ArrayView{T}"/> backed by the external buffer.
        /// The caller must ensure <paramref name="externalBuffer"/> remains valid for the duration of any kernel that uses this view.
        /// Dispose the returned <see cref="ExternalWebGPUMemoryBuffer"/> when done to release the non-owning wrapper.
        /// </returns>
        public (ArrayView<T> View, ExternalWebGPUMemoryBuffer Buffer) WrapExternalBuffer<T>(GPUBuffer externalBuffer, int elementCount)
            where T : unmanaged
        {
            int elementSize = System.Runtime.InteropServices.Marshal.SizeOf<T>();
            var memBuffer = new ExternalWebGPUMemoryBuffer(this, externalBuffer, elementCount, elementSize);
            // Build a typed ArrayView<T> over the full buffer (byte buffer reinterpreted as T)
            var rawView = memBuffer.AsRawArrayView();
            var typedView = rawView.Cast<T>();
            return (typedView, memBuffer);
        }

        /// <summary>
        /// WebGPU stream that batches multiple kernel dispatches into a single command buffer.
        /// Compute passes are accumulated in a shared GPUCommandEncoder and submitted together
        /// when Synchronize() or Flush() is called, matching CUDA's streaming dispatch model.
        /// </summary>
        private class WebGPUStream : AcceleratorStream
        {
            private readonly WebGPUAccelerator _webGpuAccelerator;
            private GPUCommandEncoder? _encoder;

            /// <summary>True while a command encoder holds recorded work that has not been submitted.
            /// Destroying a GPU resource such work references is a use-after-free that Dawn reports at the
            /// NEXT Submit, blaming the buffer rather than whatever freed it. See
            /// WebGPUAccelerator.ClearBindGroupCache.</summary>
            internal bool HasOpenEncoder => _encoder != null;

            /// <summary>True while recorded-but-unsubmitted work exists in either form (encoder or record batch).</summary>
            internal bool HasPendingWork => _encoder != null || _batchLen > 0;

            // ── Record batch (WebGPUBackend.EnableDispatchBatching; format in wwwroot/webgpuDispatchPlan.js) ──
            // PINNED (pinned-object heap, never moved): submitHeader hands JS their heap ADDRESSES and JS views the wasm
            // heap directly - no HeapView per submit. MEASURED 2026-10-02 (AOT CPU profile, DAv3 168x98): the two
            // HeapView.Create calls per submit were ~0.6 ms a frame (a JS round trip each to build and drop a typed array),
            // and the 10-argument generic Call ran through the interpreter (that instantiation is not AOT-compiled).
            private double[] _batchRec = GC.AllocateArray<double>(4096, pinned: true);
            private int _batchLen;
            private byte[] _batchData = GC.AllocateArray<byte>(16384, pinned: true);
            // submitHeader's argument block (layout in wwwroot/webgpuDispatchPlan.js submitHeader).
            private readonly double[] _submitHdr = GC.AllocateArray<double>(16, pinned: true);
            private static double _jsHeapSourceId = -1;   // the SpawnJS instance id handed to ilgpuWebGPUPlan.setHeapSource

            /// <summary>Grows a pinned batch array (contents kept). Rare: the arrays double and are kept for the stream's life.</summary>
            private static void GrowPinned<T>(ref T[] array, int minLength) where T : unmanaged
            {
                var grown = GC.AllocateArray<T>(Math.Max(array.Length * 2, minLength), pinned: true);
                array.AsSpan().CopyTo(grown);
                array = grown;
            }

            // Marshal.UnsafeAddrOfPinnedArrayElement, not Unsafe.AsPointer(ref GetArrayDataReference(...)): in a generic
            // method the latter hit "Assertion: should not be reached" in the Mono INTERPRETER's IL transform
            // (interp/transform.c:6640) and killed the runtime of every non-AOT app (2026-10-02, the PMT WebGPU lane).
            private static double AddressOf(System.Array pinnedArray)
                => (double)Marshal.UnsafeAddrOfPinnedArrayElement(pinnedArray, 0);
            private int _batchDataLen;
            private bool _batchHasUploads;   // any tag-4 upload: submitBatch stages the data arena first

            /// <summary>True while records are waiting for <see cref="FlushPending"/>.</summary>
            internal bool HasBatch => _batchLen > 0;

            /// <summary>Dispatches recorded in the current batch.</summary>
            internal int BatchedDispatches => _batchDispatchCount;

            /// <summary>Record batching is enabled and its helper script is loaded.</summary>
            internal bool BatchingAvailable => WebGPUBackend.EnableDispatchBatching && WebGPUDispatchPlan.HelperLoaded;

            /// <summary>A record batch is the open form of pending work (or nothing is open and batching is available).</summary>
            internal bool BatchingActive => _batchLen > 0 || (_encoder == null && BatchingAvailable && _webGpuAccelerator.ActiveDispatchPlan == null);

            internal void EnsureNoOpenEncoder() { if (_encoder != null) FlushPending(); }
            internal void EnsureNoBatch() { if (_batchLen > 0) FlushPending(); }

            private bool _listed;

            /// <summary>Called before anything is recorded: the accelerator submits this stream's work, too, when a buffer needs it.</summary>
            private void ListAsWorking()
            {
                if (_listed) return;
                _listed = true;
                _webGpuAccelerator._streamsWithWork.Add(this);
            }

            private void EnsureRecords(int count)
            {
                ListAsWorking();
                if (_batchLen + count <= _batchRec.Length) return;
                GrowPinned(ref _batchRec, _batchLen + count);
            }

            // Every object a record names, held until the batch is submitted. A record names it by SpawnJS id only, so an
            // ABANDONED buffer (never disposed) could be finalized before the submit: its wrapper's finalizer released the
            // id, and the next unrelated submit failed "upload target ... is not held" (a failed model load on an Apple
            // Mac, SpawnGen / ML 5.8.73, Tuvok 2026-12-15). Disposal already submits first (WebGPUMemoryBuffer).
            private readonly List<SpawnDev.SpawnJS.SpawnJSObject> _batchRoots = new();

            private double IdOf(SpawnDev.SpawnJS.SpawnJSObject obj, string what)
            {
                double id = obj.JSRef?.Id ?? throw new InvalidOperationException($"[WebGPU] {what} has no JS reference (disposed?)");
                _batchRoots.Add(obj);
                return id;
            }

            // Dispatches in the current batch, and how many of them were noted for GPU timing (WebGPUBackend.EnableDispatchTimestamps).
            // The JS side times EVERY dispatch of a batch it is told to time, so a batch is timed only when all were noted.
            private int _batchDispatchCount, _batchTimedCount;
            private bool _batchTimedMode;
            internal void NoteTimedDispatch() => _batchTimedCount++;

            /// <summary>Submits the open batch when its dispatches were recorded with the other GPU-timing setting, so
            /// every batch is timed entirely or not at all. Called before a dispatch records anything.</summary>
            internal void EnsureTimingMode(bool timed)
            {
                if (_batchDispatchCount > 0 && timed != _batchTimedMode) FlushPending();
                _batchTimedMode = timed;
            }

            internal void BatchDispatch(SpawnDev.SpawnJS.SpawnJSObject pipeline, SpawnDev.SpawnJS.SpawnJSObject layout, List<GPUBindGroupEntry> entries, uint x, uint y, uint z)
            {
                _batchDispatchCount++;
                EnsureRecords(7 + 4 * entries.Count);
                var r = _batchRec;
                int i = _batchLen;
                r[i] = 0; r[i + 1] = IdOf(pipeline, "pipeline"); r[i + 2] = IdOf(layout, "bind group layout");
                r[i + 3] = entries.Count; r[i + 4] = x; r[i + 5] = y; r[i + 6] = z;
                i += 7;
                foreach (var e in entries)
                {
                    var binding = e.Resource?.Value as GPUBufferBinding
                        ?? throw new NotSupportedException($"[WebGPU] batched dispatch: binding {e.Binding} is not a buffer binding");
                    r[i] = e.Binding;
                    r[i + 1] = IdOf(binding.Buffer ?? throw new InvalidOperationException($"[WebGPU] binding {e.Binding} has no buffer"), "buffer");
                    r[i + 2] = binding.Offset ?? 0;
                    r[i + 3] = binding.Size.HasValue ? binding.Size.Value : -1;
                    i += 4;
                }
                _batchLen = i;
            }

            internal void BatchCopy(GPUBuffer src, ulong srcOffset, GPUBuffer dst, ulong dstOffset, ulong size)
            {
                EnsureRecords(6);
                var r = _batchRec; int i = _batchLen;
                r[i] = 1; r[i + 1] = IdOf(src, "copy source"); r[i + 2] = srcOffset; r[i + 3] = IdOf(dst, "copy destination"); r[i + 4] = dstOffset; r[i + 5] = size;
                _batchLen = i + 6;
            }

            internal void BatchClear(GPUBuffer buffer, ulong offset, ulong size)
            {
                EnsureRecords(4);
                var r = _batchRec; int i = _batchLen;
                r[i] = 2; r[i + 1] = IdOf(buffer, "clear target"); r[i + 2] = offset; r[i + 3] = size;
                _batchLen = i + 4;
            }

            /// <summary>Queues <c>queue.writeBuffer(buffer, 0, bytes)</c> for the submit, from the batch's byte arena.
            /// Only for buffers this batch alone uses (the per-dispatch scalar / stride / lock buffers).</summary>
            internal void BatchWrite(GPUBuffer buffer, byte[] bytes) => BatchWrite(buffer, bytes, bytes.Length);

            /// <summary><see cref="BatchWrite(GPUBuffer, byte[])"/> of the first <paramref name="len"/> bytes (the bytes are
            /// copied into the arena now, so the caller may reuse <paramref name="bytes"/>).</summary>
            internal void BatchWrite(GPUBuffer buffer, byte[] bytes, int len)
            {
                if ((len & 3) != 0) throw new InvalidOperationException($"[WebGPU] batched writeBuffer of {len} bytes: must be a multiple of 4");
                if (_batchDataLen + len > _batchData.Length)
                    GrowPinned(ref _batchData, _batchDataLen + len);
                System.Buffer.BlockCopy(bytes, 0, _batchData, _batchDataLen, len);
                EnsureRecords(5);
                var r = _batchRec; int i = _batchLen;
                r[i] = 3; r[i + 1] = IdOf(buffer, "write target"); r[i + 2] = 0; r[i + 3] = _batchDataLen; r[i + 4] = len;
                _batchLen = i + 5;
                _batchDataLen += len;
            }

            /// <summary>
            /// Largest host upload recorded into the batch instead of flushing (<see cref="BatchUpload"/>). Bigger
            /// uploads (weights, images) keep the flush + direct writeBuffer path.
            /// </summary>
            internal const int MaxBatchedUploadBytes = 64 * 1024;

            /// <summary>
            /// Records an ORDERED host upload of <paramref name="length"/> bytes at <paramref name="src"/> into
            /// <paramref name="buffer"/> at <paramref name="byteOffset"/>: the bytes are copied into the batch arena
            /// now (the caller may reuse its source), and submitBatch encodes a staging-&gt;target copy exactly where
            /// this record sits. Returns false (caller flushes + writes directly) when it cannot be recorded.
            /// </summary>
            /// <remarks>
            /// A small <c>CopyFromCPU</c> used to FLUSH the batch and then cross to JS for its own writeBuffer -
            /// flush-then-write is what orders it after the dispatches that may still read the buffer. MEASURED
            /// 2026-09-30: 212 such flushes in one DAv3 Small 518 forward (shape values the executor materializes as
            /// tensors), each a submit crossing plus a write crossing. Recorded, it is one copy command in order.
            /// </remarks>
            internal unsafe bool BatchUpload(GPUBuffer buffer, long byteOffset, IntPtr src, int length)
            {
                if (length <= 0 || length > MaxBatchedUploadBytes || (length & 3) != 0 || (byteOffset & 3) != 0) return false;
                if (_batchDataLen + length > _batchData.Length)
                    GrowPinned(ref _batchData, _batchDataLen + length);
                new ReadOnlySpan<byte>((void*)src, length).CopyTo(_batchData.AsSpan(_batchDataLen));
                EnsureRecords(5);
                var r = _batchRec; int i = _batchLen;
                r[i] = 4; r[i + 1] = IdOf(buffer, "upload target"); r[i + 2] = byteOffset; r[i + 3] = _batchDataLen; r[i + 4] = length;
                _batchLen = i + 5;
                _batchDataLen += length;
                _batchHasUploads = true;
                return true;
            }

            // ── Scalar arena (WebGPUBackend.BatchScalarArena) ──
            // Two per-stream GPU buffers of 256-byte slots: [0] read (packed scalars, view strides), [1] read_write
            // (struct scalars). A batch fills slots from 0 in dispatch order into the CPU mirror; SubmitBatch uploads
            // each arena's used prefix in ONE writeBuffer before anything in the batch is submitted. Reusing the arena
            // next batch is safe for the reason the upload staging buffer is: writeBuffer executes after all
            // previously submitted work.
            internal const int ArenaSlotBytes = 256;
            private readonly GPUBuffer?[] _arena = new GPUBuffer?[2];
            private readonly int[] _arenaCap = { 512, 64 };     // slots; doubled (for the next batch) on overflow
            private readonly int[] _arenaUsed = new int[2];
            private readonly byte[]?[] _arenaData = new byte[]?[2];
            private readonly bool[] _arenaOverflowed = new bool[2];

            /// <summary>
            /// Makes room for one dispatch's arena slots (at most <paramref name="slots"/> per arena) before anything of
            /// that dispatch is recorded: when the batch's arenas cannot hold them, the batch is submitted now (a flush is
            /// always legal) and the full arena is regrown for the next batch, so a steady workload settles on ONE batch
            /// per flush point again.
            /// </summary>
            internal void EnsureArenaRoom(int slots)
            {
                if (!WebGPUBackend.BatchScalarArena) return;
                // No records pending = no dispatch references a slot (slots handed out by a dispatch that then threw or
                // ended early never got a record). Without this they piled up until a submit that never came - every
                // "overflow" regrew the arena for nothing (seen in the DiagRunKernelStopAfter ablations, 2026-10-02).
                if (_batchLen == 0) { _arenaUsed[0] = 0; _arenaUsed[1] = 0; }
                for (int a = 0; a < 2; a++)
                    if (_arenaUsed[a] + slots > _arenaCap[a]) _arenaOverflowed[a] = true;
                if (!_arenaOverflowed[0] && !_arenaOverflowed[1]) return;
                WebGPUBackend.ScalarArenaOverflows++;
                FlushPending();   // submits with the CURRENT arenas, resets the used counts
                for (int a = 0; a < 2; a++)
                {
                    if (!_arenaOverflowed[a]) continue;
                    _arenaOverflowed[a] = false;
                    int cap = _arenaCap[a];
                    while (cap < slots) cap *= 2;
                    _arenaCap[a] = cap * 2;
                    // The submitted batch may still be executing against the old buffer; destroy() is legal here (work
                    // is validated at submit) and the memory is released when that work completes.
                    var old = _arena[a];
                    _arena[a] = null;
                    _arenaData[a] = null;
                    if (old != null) { try { old.Destroy(); old.Dispose(); } catch { } }
                }
            }

            /// <summary>
            /// Copies <paramref name="len"/> bytes of <paramref name="bytes"/> into the next slot of the read
            /// (<paramref name="writable"/> false) or read_write arena and returns the 256-byte binding of that slot.
            /// False when the arena is off or the value does not fit a slot - the caller binds a pooled buffer instead.
            /// The caller must have reserved the slot with <see cref="EnsureArenaRoom"/>.
            /// </summary>
            internal bool TryArenaSlot(bool writable, byte[] bytes, int len, out GPUBufferBinding binding)
            {
                binding = null!;
                if (!WebGPUBackend.BatchScalarArena || len > ArenaSlotBytes) return false;
                int a = writable ? 1 : 0;
                int k = _arenaUsed[a];
                var buffer = ArenaBuffer(a);
                System.Buffer.BlockCopy(bytes, 0, _arenaData[a]!, k * ArenaSlotBytes, len);
                _arenaUsed[a] = k + 1;
                WebGPUBackend.ScalarArenaSlotsUsed[a]++;
                binding = new GPUBufferBinding { Buffer = buffer, Offset = (ulong)(k * ArenaSlotBytes), Size = ArenaSlotBytes };
                return true;
            }

            /// <summary>The buffer of arena <paramref name="a"/> (0 read, 1 read_write), created at its first use, with room for one more slot.</summary>
            private GPUBuffer ArenaBuffer(int a)
            {
                if (_arenaUsed[a] >= _arenaCap[a]) throw new InvalidOperationException("[WebGPU] scalar arena slot not reserved (EnsureArenaRoom)");
                if (_arena[a] is { } existing) return existing;
                var device = _webGpuAccelerator.NativeAccelerator.NativeDevice!;
                var buffer = _arena[a] = device.CreateBuffer(new GPUBufferDescriptor
                {
                    Label = a == 1 ? "ScalarArenaRW" : "ScalarArena",
                    Size = (ulong)(_arenaCap[a] * ArenaSlotBytes),
                    Usage = GPUBufferUsage.Storage | GPUBufferUsage.CopyDst,
                });
                _arenaData[a] = new byte[_arenaCap[a] * ArenaSlotBytes];
                return buffer;
            }

            /// <summary>
            /// Records a dispatch straight from its arguments (the same record as <see cref="BatchDispatch"/>, the scalars in an arena
            /// slot). False, with nothing recorded, when the launch needs the general path.
            /// </summary>
            internal bool TryDirectDispatch(WebGPUDirectLaunch launch, object[] args, SpawnDev.SpawnJS.SpawnJSObject pipeline,
                SpawnDev.SpawnJS.SpawnJSObject layout, uint dimX, uint dimY, uint dimZ, uint gridX, uint x, uint y, uint z)
            {
                int scalarBytes = launch.ScalarBytes, slot = 0;
                GPUBuffer? arena = null;
                Span<byte> data = default;
                if (scalarBytes > 0)
                {
                    if (!WebGPUBackend.BatchScalarArena) return false;
                    EnsureArenaRoom(1);
                    arena = ArenaBuffer(0);
                    slot = _arenaUsed[0] * ArenaSlotBytes;
                    data = _arenaData[0].AsSpan(slot, scalarBytes);
                    data.Clear();
                }
                int count = 7 + 4 * launch.BindingCount, rooted = _batchRoots.Count;
                EnsureRecords(count);
                var r = _batchRec.AsSpan(_batchLen, count);
                if (!launch.TryWrite(_webGpuAccelerator, args, dimX, dimY, dimZ, gridX, r.Slice(7), data, _batchRoots))
                {
                    _batchRoots.RemoveRange(rooted, _batchRoots.Count - rooted);
                    return false;
                }
                r[0] = 0; r[1] = IdOf(pipeline, "pipeline"); r[2] = IdOf(layout, "bind group layout");
                r[3] = launch.BindingCount; r[4] = x; r[5] = y; r[6] = z;
                if (arena != null)
                {
                    int at = count - 4;
                    r[at] = launch.BindingCount - 1; r[at + 1] = IdOf(arena, "scalar arena"); r[at + 2] = slot; r[at + 3] = ArenaSlotBytes;
                    _arenaUsed[0]++;
                    WebGPUBackend.ScalarArenaSlotsUsed[0]++;
                }
                _batchDispatchCount++;
                _batchLen += count;
                return true;
            }

            /// <summary>
            /// Test check (<see cref="WebGPUBackend.VerifyScalarPacking"/>): the direct form of the dispatch recorded last has the same
            /// bindings and scalar bytes. False when that launch needs the general path.
            /// </summary>
            internal bool CompareDirectDispatch(WebGPUDirectLaunch launch, object[] args, uint dimX, uint dimY, uint dimZ, uint gridX, byte[]? packed, string kernelName)
            {
                var entries = new double[4 * launch.BindingCount];
                var data = new byte[launch.ScalarBytes];
                if (!launch.TryWrite(_webGpuAccelerator, args, dimX, dimY, dimZ, gridX, entries, data, null)) return false;
                int viewNumbers = 4 * (launch.BindingCount - (data.Length > 0 ? 1 : 0));   // the scalar binding is another slot by nature
                bool same = _batchRec.AsSpan(_batchLen - entries.Length, viewNumbers).SequenceEqual(entries.AsSpan(0, viewNumbers))
                    && (data.Length == 0 || (packed != null && packed.AsSpan(0, data.Length).SequenceEqual(data)));
                if (!same)
                    throw new InvalidOperationException($"[WebGPU] the direct launch of kernel '{kernelName}' differs from the general one: bindings "
                        + $"[{string.Join(", ", entries[..viewNumbers])}] vs [{string.Join(", ", _batchRec.AsSpan(_batchLen - entries.Length, viewNumbers).ToArray())}], "
                        + $"scalars {Convert.ToHexString(data)} vs {(packed == null ? "none" : Convert.ToHexString(packed, 0, data.Length))}");
                return true;
            }

            private void DestroyArenas()
            {
                for (int a = 0; a < 2; a++)
                {
                    var old = _arena[a];
                    _arena[a] = null;
                    _arenaData[a] = null;
                    _arenaUsed[a] = 0;
                    if (old != null) { try { old.Destroy(); old.Dispose(); } catch { } }
                }
            }


            private void SubmitBatch()
            {
                var device = _webGpuAccelerator.NativeAccelerator.NativeDevice!;
                try
                {
                    var js = SpawnDev.SpawnJS.SpawnJSRuntime.Instance;
                    double heapSourceId = js.DotnetInstance.Id;
                    if (_jsHeapSourceId != heapSourceId)
                    {
                        js.Call<double, int>("ilgpuWebGPUPlan.setHeapSource", heapSourceId);
                        _jsHeapSourceId = heapSourceId;
                    }
                    // The arenas' used prefixes ride at the END of the data array: [batch bytes][read arena][read_write arena].
                    int arenaR = _arenaUsed[0] * ArenaSlotBytes, arenaW = _arenaUsed[1] * ArenaSlotBytes;
                    int dataLen = _batchDataLen;
                    if (arenaR + arenaW > 0)
                    {
                        if (dataLen + arenaR + arenaW > _batchData.Length)
                            GrowPinned(ref _batchData, dataLen + arenaR + arenaW);
                        if (arenaR > 0) System.Buffer.BlockCopy(_arenaData[0]!, 0, _batchData, dataLen, arenaR);
                        if (arenaW > 0) System.Buffer.BlockCopy(_arenaData[1]!, 0, _batchData, dataLen + arenaR, arenaW);
                        dataLen += arenaR + arenaW;
                    }
                    double arenaRId = arenaR > 0 ? IdOf(_arena[0]!, "scalar arena") : 0;
                    double arenaWId = arenaW > 0 ? IdOf(_arena[1]!, "scalar arena (read_write)") : 0;
                    var h = _submitHdr;
                    h[0] = IdOf(device, "device");
                    h[1] = AddressOf(_batchRec); h[2] = _batchLen;
                    h[3] = AddressOf(_batchData); h[4] = dataLen;
                    h[5] = WebGPUBackend.MaxReplayPassesPerSubmit;
                    h[6] = _batchHasUploads ? _batchDataLen : 0;
                    h[7] = arenaRId; h[8] = arenaR; h[9] = arenaWId; h[10] = arenaW;
                    h[11] = WebGPUBackend.BatchSinglePass ? 1 : 0;
                    h[12] = WebGPUBackend.DiagSubmitAblation;
                    h[13] = WebGPUBackend.BatchBindGroupReuse ? 1 : 0;
                    bool timed = _batchTimedCount > 0 && _batchTimedCount == _batchDispatchCount;
                    if (_batchTimedCount > 0 && !timed)
                    {
                        // EnableDispatchTimestamps changed inside this batch: time none of it, and forget what was noted
                        var noted = _webGpuAccelerator._timedDispatches;
                        noted.RemoveRange(noted.Count - _batchTimedCount, _batchTimedCount);
                    }
                    h[14] = timed ? 1 : 0;
                    long t0 = WebGPUBackend.EnableDispatchProfiling ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                    js.Call<double, int>("ilgpuWebGPUPlan.submitHeader", AddressOf(h));
                    if (t0 != 0)
                    {
                        WebGPUBackend.ProfileBatchSubmitMs += (System.Diagnostics.Stopwatch.GetTimestamp() - t0) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
                        WebGPUBackend.ProfileBatchSubmitCount++;
                    }
                }
                finally
                {
                    // Never resubmit a batch, even one that threw part-way: its records name resources that the
                    // cleanup below is about to release.
                    _batchLen = 0;
                    _batchRoots.Clear();
                    _batchDataLen = 0;
                    _batchHasUploads = false;
                    _batchDispatchCount = 0;
                    _batchTimedCount = 0;
                    _arenaUsed[0] = 0;
                    _arenaUsed[1] = 0;
                }
            }
            private readonly List<GPUBindGroup> _pendingBindGroups = new();
            private readonly List<GPUBuffer> _pendingScalarBuffers = new();
            private readonly List<GPUBuffer> _pendingCoalesceBuffers = new();
            private int _pendingPassCount;

            public WebGPUStream(Accelerator acc) : base(acc)
            {
                _webGpuAccelerator = (WebGPUAccelerator)acc;
            }

            /// <summary>
            /// Gets or creates the shared command encoder for this batch.
            /// </summary>
            internal GPUCommandEncoder GetOrCreateEncoder()
            {
                if (_encoder == null)
                {
                    var device = _webGpuAccelerator.NativeAccelerator.NativeDevice!;
                    ListAsWorking();
                    _encoder = device.CreateCommandEncoder();
                    _pendingPassCount = 0;
                }
                return _encoder;
            }

            /// <summary>
            /// Defer a bind group's disposal until the batch is flushed.
            /// </summary>
            internal void DeferBindGroupDisposal(GPUBindGroup bg) => _pendingBindGroups.Add(bg);

            /// <summary>
            /// Defer a scalar buffer's return to pool until the batch is flushed.
            /// </summary>
            internal void DeferScalarReturn(GPUBuffer buf) => _pendingScalarBuffers.Add(buf);

            /// <summary>
            /// Defer destruction of a coalesced storage buffer until the batch is flushed.
            /// Coalesce buffers are allocated fresh per dispatch (size varies with kernel
            /// parameter shape) and not pooled; we destroy them after the GPU has consumed
            /// the bind group. Skipping the pool keeps memory usage bounded for varied workloads.
            /// </summary>
            internal void DeferCoalesceBufferDestroy(GPUBuffer buf) => _pendingCoalesceBuffers.Add(buf);

            /// <summary>
            /// Internal submit: Finish the command encoder and submit to the GPU queue, then dispose
            /// deferred bind groups and return scalar buffers to pool. Used by the public sync
            /// <see cref="Flush"/> (a fire-and-forget submit, valid synchronously on WebGPU), by
            /// Dispose, and by the accelerator's FlushPendingCommands / SynchronizeAsync drain.
            /// </summary>
            [UnconditionalSuppressMessage("Trimming", "IL2026", Justification = global::ILGPU.Util.TrimmingAnnotations.DiagnosticStackFrame)]
        public void FlushPending()
            {
                if (_listed)
                {
                    _listed = false;
                    _webGpuAccelerator._streamsWithWork.Remove(this);
                }
                if (_encoder == null && _batchLen == 0) return;

                if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPU] Flushing batch: {_pendingPassCount} compute passes");

                if (_batchLen > 0)
                {
                    if (WebGPUBackend.EnableDispatchProfiling && WebGPUBackend.ProfileSubmitCallers)
                    {
                        var st = new System.Diagnostics.StackTrace(1, false);
                        var parts = new List<string>();
                        for (int f = 0; f < st.FrameCount && parts.Count < 7; f++)
                        {
                            var m = st.GetFrame(f)?.GetMethod();
                            if (m == null) continue;
                            parts.Add($"{m.DeclaringType?.Name}.{m.Name}");
                        }
                        var key = string.Join(" < ", parts);
                        WebGPUBackend.ProfileBatchSubmitCallers[key] = WebGPUBackend.ProfileBatchSubmitCallers.GetValueOrDefault(key) + 1;
                    }
                    SubmitBatch();
                }
                else
                {
                    using var cmd = _encoder!.Finish();
                    _webGpuAccelerator.NativeAccelerator.Queue!.Submit(new[] { cmd });
                    _encoder.Dispose();
                    _encoder = null;
                }

                // 🔴 THE SUBMIT IS WHAT MAKES A CACHED SCALAR BUFFER REWRITABLE AGAIN. Everything recorded
                // has now been handed to the queue, so no unexecuted dispatch can still be holding one.
                // Clearing these marks here - at the ONE place dispatches are submitted - is what lets the
                // fixed-shape decode loop keep rewriting its scalars every step while a batched graph
                // cannot corrupt an in-flight dispatch. See BindGroupCacheEntry.UsedSinceFlush.
                if (!_webGpuAccelerator.HasPendingWorkAny) _webGpuAccelerator.MarkBindGroupCacheFlushed();   // another stream may hold one
                _webGpuAccelerator.StreamSubmitCount++;

                // Clean up deferred resources
                foreach (var bg in _pendingBindGroups)
                    bg.Dispose();
                _pendingBindGroups.Clear();

                var poolDevice = _webGpuAccelerator.NativeAccelerator.NativeDevice!;
                foreach (var buf in _pendingScalarBuffers)
                    ReturnPooledScalarBuffer(buf, poolDevice);
                _pendingScalarBuffers.Clear();

                foreach (var buf in _pendingCoalesceBuffers)
                {
                    try { buf.Destroy(); buf.Dispose(); } catch { /* swallow on flush */ }
                }
                _pendingCoalesceBuffers.Clear();

                _pendingPassCount = 0;
            }

            /// <summary>
            /// Track that a compute pass was appended to the current batch.
            /// </summary>
            internal void IncrementPassCount() => _pendingPassCount++;

            /// <summary>
            /// Flush (submit) is fire-and-forget and valid synchronously on WebGPU: it finishes the
            /// batched command encoder and submits it to the GPU queue — a synchronous JS call that
            /// does NOT wait for completion. Only the WAIT (<see cref="Synchronize"/>) is async-only
            /// on browser. This is the honest "start the work" half of the contract.
            /// </summary>
            public override void Flush() => FlushPending();

            /// <summary>
            /// Host->device upload is <c>queue.writeBuffer</c>, which consumes the host source
            /// synchronously, so the sync CopyFromCPU completion is a no-op on WebGPU.
            /// </summary>
            protected override void EnsureHostCopyConsumed() { }

            public override void Synchronize() =>
                throw new NotSupportedException(
                    "Synchronous Synchronize() is desktop-only on WebGPU; use `await SynchronizeAsync()` " +
                    "to wait, or `Flush()` to submit without waiting.");

            /// <summary>
            /// Real async drain — forwards to the owning accelerator so submitted
            /// GPU work is actually awaited (the sync <see cref="Synchronize"/> only
            /// flushes the encoder).
            /// </summary>
            public override Task SynchronizeAsync() =>
                WebGPUAcceleratorExtensions.SynchronizeAsync((WebGPUAccelerator)Accelerator);

            protected override void DisposeAcceleratorObject(bool disposing)
            {
                if (disposing)
                {
                    FlushPending();
                    DestroyArenas();
                }
            }

            protected override global::ILGPU.Runtime.ProfilingMarker AddProfilingMarkerInternal() => throw new NotSupportedException();
        }
    }

    /// <summary>
    /// Represents a compiled WebGPU kernel ready for execution.
    /// </summary>
    public class WebGPUKernel : Kernel
    {
        /// <summary>
        /// Creates a new WebGPU kernel instance.
        /// </summary>
        /// <param name="accelerator">The parent accelerator.</param>
        /// <param name="compiledKernel">The compiled kernel.</param>
        /// <param name="launcher">The launcher method info.</param>
        public WebGPUKernel(Accelerator accelerator, CompiledKernel compiledKernel, MethodInfo launcher) : base(accelerator, compiledKernel, launcher) { }

        /// <summary>
        /// Gets the WebGPU-specific compiled kernel.
        /// </summary>
        public new WebGPUCompiledKernel CompiledKernel => (WebGPUCompiledKernel)base.CompiledKernel;

        /// <summary>The shader of this kernel's last launch, for the configuration <see cref="LastShaderKey"/>. Valid only while
        /// <see cref="LastShaderEpoch"/> equals the accelerator's: an evicted shader is disposed.</summary>
        internal WebGPUComputeShader? LastShader;
        /// <summary>The launch configuration <see cref="LastShader"/> was resolved for.</summary>
        internal WebGPUAccelerator.ShaderResolveKey LastShaderKey;
        /// <summary>The accelerator's shader-cache epoch at that time; 0 = no shader yet.</summary>
        internal int LastShaderEpoch;

        /// <inheritdoc/>
        public override void LaunchBoxed(AcceleratorStream stream, object dimension, object[] args) =>
            WebGPUAccelerator.RunKernel(this, stream, dimension, args);

        /// <inheritdoc/>
        protected override void DisposeAcceleratorObject(bool disposing) { }
    }
}