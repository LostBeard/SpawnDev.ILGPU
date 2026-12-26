using System.Diagnostics.CodeAnalysis;
// ---------------------------------------------------------------------------------------
//                                 SpawnDev.ILGPU.WebGPU
//                        Copyright (c) 2024 SpawnDev Project
//
// File: WebGPUBackend.cs
//
// WebGPU/WGSL backend for ILGPU using CodeGeneratorBackend pattern.
// ---------------------------------------------------------------------------------------

using global::ILGPU;
using global::ILGPU.Backends;
using global::ILGPU.Backends.EntryPoints;
using global::ILGPU.IR;
using global::ILGPU.IR.Transformations;
using global::ILGPU.IR.Analyses;
using global::ILGPU.IR.Intrinsics;
using ILGPU.Algorithms;
using ILGPU.Runtime;
using System.Reflection;
using System.Text;

namespace SpawnDev.ILGPU.WebGPU.Backend
{
    /// <summary>
    /// Diagnostic categories for WebGPU backend logging.
    /// Use with <see cref="WebGPUBackend.DiagnosticFlags"/> to enable per-category output.
    /// </summary>
    [Flags]
    public enum WGSLDiagnostics
    {
        /// <summary>No diagnostic output.</summary>
        None = 0,
        /// <summary>Category for shared (workgroup) memory diagnostics.</summary>
        SharedMemory = 1 << 0,
        /// <summary>Category for uniformity analysis diagnostics.</summary>
        Uniformity = 1 << 1,
        /// <summary>Category for helper inlining diagnostics.</summary>
        Inlining = 1 << 2,
        /// <summary>Category for binding / bind group diagnostics.</summary>
        Bindings = 1 << 3,
        /// <summary>Category for dispatch diagnostics.</summary>
        Dispatch = 1 << 4,
        /// <summary>Category for shader compilation diagnostics.</summary>
        Compilation = 1 << 5,
        /// <summary>All categories.</summary>
        All = SharedMemory | Uniformity | Inlining | Bindings | Dispatch | Compilation,
    }

    /// <summary>
    /// A compiled WGSL shader entry in the registry, keyed by kernel name.
    /// Provides structural metadata derived from the generated WGSL source.
    /// </summary>
    public record WGSLEntry(
        string KernelName,
        string Source,
        int WorkgroupSize,
        int SharedMemoryBytes,
        int BindingCount,
        int LineCount,
        int EmulationFunctionCount,
        string[] SharedMemoryVars,
        bool UsesBarriers,
        bool UsesAtomics,
        bool UsesSubgroups,
        bool UniformityTransformApplied,
        bool UsesI64Emulation,
        bool UsesF64Emulation,
        DateTime Timestamp);

    /// <summary>
    /// WebGPU/WGSL backend for ILGPU.
    /// Compiles ILGPU IR to WGSL shader code using the CodeGeneratorBackend pattern.
    /// </summary>
    public class WebGPUBackend : CodeGeneratorBackend<
        WGSLIntrinsic.Handler,
        WGSLCodeGenerator.GeneratorArgs,
        WGSLCodeGenerator,
        StringBuilder>
    {

        /// <summary>
        /// The backend type constant for WebGPU.
        /// </summary>
        public const BackendType BackendTypeWebGPU = BackendType.WebGPU; // Ensure this matches ILGPU's BackendType enum for WebGPU (if defined)

        #region Pre-compiled Regex Patterns

        // the per-`if` uniform flags (WGSLKernelFunctionGenerator.BeginUniformIf)
        private static readonly System.Text.RegularExpressions.Regex s_uniformIfFlagPattern =
            new(@"\b_uf_if_\d+\b", System.Text.RegularExpressions.RegexOptions.Compiled);

        // a subgroup function or builtin value
        private static readonly System.Text.RegularExpressions.Regex s_subgroupUsePattern =
            new(@"\bsubgroup(?:_size|_invocation_id|_id|[A-Z]\w*\()", System.Text.RegularExpressions.RegexOptions.Compiled);

        // Group.Broadcast's variables (WGSLCodeGenerator.GenerateCode(Broadcast))
        private static readonly System.Text.RegularExpressions.Regex s_broadcastTempPattern =
            new(@"\b_broadcast_temp_\w+", System.Text.RegularExpressions.RegexOptions.Compiled);

        // @workgroup_size(x[,y[,z]]) extraction
        private static readonly System.Text.RegularExpressions.Regex s_workgroupSizePattern =
            new(@"@workgroup_size\((\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?\)",
                System.Text.RegularExpressions.RegexOptions.Compiled);

        // @workgroup_size(x) — first dimension only
        private static readonly System.Text.RegularExpressions.Regex s_workgroupSizeSimplePattern =
            new(@"@workgroup_size\((\d+)",
                System.Text.RegularExpressions.RegexOptions.Compiled);

        // var<workgroup> shared memory declarations
        private static readonly System.Text.RegularExpressions.Regex s_sharedMemoryPattern =
            new(@"var<workgroup>\s+\w+\s*:\s*array<\w+,\s*(\d+)>",
                System.Text.RegularExpressions.RegexOptions.Compiled);

        #endregion

        /// <summary>
        /// TEST SWITCH: pack every dispatch's scalars twice - the current packer and the legacy reference
        /// (WebGPUAccelerator.PackScalarsLegacy) - and throw on any byte difference. Off by default. Run the WebGPU
        /// test lanes with it on after touching scalar packing: every dispatch of every test becomes an equivalence check.
        /// </summary>
        public static bool VerifyScalarPacking { get; set; }

        /// <summary>
        /// True (default): the argument layout of a kernel without struct arguments (which argument goes to which binding or
        /// scalar slot) is worked out at its first launch and reused. False: at every launch, as through 5.4.95. For
        /// comparisons; <see cref="VerifyScalarPacking"/> also compares the kept layout with a new one at every launch.
        /// </summary>
        public static bool ReuseArgumentLayout { get; set; } = true;

        /// <summary>
        /// True (default): a launch with a known argument layout, 1D views and plain scalars writes its batch record straight from
        /// its arguments. False: every launch takes the general path, which builds binding objects first. For comparisons; needs
        /// <see cref="ReuseArgumentLayout"/>. With <see cref="VerifyScalarPacking"/> launches take the general path and the direct
        /// one is compared with it.
        /// </summary>
        public static bool DirectLaunch { get; set; } = true;

        /// <summary>
        /// Controls whether verbose logging is enabled. Set to true to enable console output.
        /// Setting this to true also sets <see cref="DiagnosticFlags"/> to <see cref="WGSLDiagnostics.All"/>.
        /// </summary>
        public static bool VerboseLogging
        {
            get => DiagnosticFlags != WGSLDiagnostics.None;
            set => DiagnosticFlags = value ? WGSLDiagnostics.All : WGSLDiagnostics.None;
        }

        /// <summary>
        /// Per-category diagnostic flags. Set individual flags to enable focused logging.
        /// </summary>
        public static WGSLDiagnostics DiagnosticFlags { get; set; } = WGSLDiagnostics.None;

        /// <summary>
        /// Stores the last generated WGSL source for debugging.
        /// </summary>
        public static string? LastGeneratedWGSL { get; set; }

        /// <summary>
        /// Named registry of all compiled WGSL shaders, keyed by kernel name.
        /// Replaces the old flat list for instant lookup.
        /// </summary>
        public static Dictionary<string, WGSLEntry> WGSLRegistry { get; } = new();

        /// <summary>
        /// Flat list of all generated WGSL sources (backward-compatible with demo UI).
        /// </summary>
        public static List<string> AllGeneratedWGSL { get; set; } = new List<string>();

        /// <summary>
        /// When true, emits IR StringValue nodes as WGSL comments (e.g. "// String: index out of range").
        /// Default false — these comments appear ~42 times per kernel and add noise.
        /// </summary>
        public static bool EmitDebugStrings { get; set; } = false;

        /// <summary>
        /// Enables shader pipeline caching. Disable for debugging shader compilation issues.
        /// When enabled, compiled shaders are cached and reused across kernel invocations.
        /// </summary>
        public static bool EnableShaderCaching { get; set; } = true;

        /// <summary>
        /// Upper bound on entries kept in a WebGPU accelerator's shader cache. <b>0 (default) = unlimited</b>,
        /// which preserves the historical behaviour: the cache holds one GPUShaderModule + GPUComputePipeline
        /// + GPUBindGroupLayout per distinct (WGSL, override-constants) pair for the accelerator's entire life,
        /// and is only emptied on Dispose.
        /// <para>
        /// Unlimited is fine for an app with a FIXED kernel set - it compiles each kernel once and flatlines.
        /// It is NOT fine for a workload that keeps minting new kernels (many lambda specializations, or ML
        /// with many shapes): every distinct kernel permanently retains a compiled pipeline (GPU machine code)
        /// plus its full WGSL source string held as the dictionary key, with no pressure valve.
        /// </para>
        /// <para>
        /// Set a positive value to cap it. Eviction is least-recently-used - a cache HIT refreshes the entry -
        /// so a working set that fits under the cap still hits ~100% of the time. Evicted shaders are disposed,
        /// and every cache that holds a reference to them (the dispatch-path shader-resolution cache and the
        /// bind-group cache) is invalidated in lockstep, so an eviction can never hand out a disposed pipeline.
        /// </para>
        /// </summary>
        public static int MaxCachedShaders { get; set; } = 0;

        /// <summary>
        /// Enables reflection metadata caching for parameter types.
        /// When enabled, PropertyInfo/FieldInfo lookups are cached to avoid per-call reflection.
        /// </summary>
        public static bool EnableReflectionCaching { get; set; } = true;

        /// <summary>
        /// Enables recycling of the 256-byte <c>_scalar_params</c> buffer every dispatch with scalar
        /// kernel parameters needs, instead of creating and destroying one per dispatch.
        /// </summary>
        /// <remarks>
        /// Buffers are returned to the pool in <c>WebGPUStream.FlushPending</c>, immediately AFTER
        /// <c>Queue.Submit</c> - never while a dispatch is still only recorded in the command
        /// encoder. Reuse therefore issues its <c>queue.writeBuffer</c> after the submit that
        /// consumed the previous contents.
        /// <para>
        /// This shipped disabled with the note "Pooled buffers may be reused before the GPU finishes
        /// reading from them." MEASURED 2026-09-15, that is not what was happening: the pool was one
        /// flat list shared by EVERY device, so a second accelerator rented another device's buffer and
        /// Dawn refused the bind group ("[Buffer "PooledScalar"] is associated with [Device], and
        /// cannot be used with [Device]"). The pool is per-device now. The reuse-too-early hazard was
        /// then tested for directly and does not occur, because buffers go back to the pool only in
        /// <c>WebGPUStream.FlushPending</c>, after the submit.
        /// </para>
        /// <para>
        /// The gates are <c>BackendTestBase.ScalarBufferPool_RecycledAcrossSubmits_MatchesUnpooled</c>
        /// (one dispatch per submit - the tightest recycle) and
        /// <c>ScalarBufferPool_BatchedDispatches_MatchesUnpooled</c> (96 dispatches over 4 submits - the
        /// graph-executor shape). Both run the sequence with pooling off and on and require
        /// BIT-IDENTICAL results. Do not change this default without both green - the failure mode is
        /// silent wrong arithmetic, not an error.
        /// </para>
        /// </remarks>
        public static bool EnableBufferPooling { get; set; } = true;

        /// <summary>
        /// Maximum scalar buffers parked in the pool. Must exceed the peak number of dispatches in a
        /// single batch, or the excess is destroyed at flush and pooling buys nothing (see
        /// <c>WebGPUAccelerator.ReturnPooledScalarBuffer</c>). 256 bytes each.
        /// </summary>
        public static int MaxPooledScalarBuffers { get; set; } = 8192;

        /// <summary>
        /// Compute passes per <c>queue.submit</c> when replaying a captured dispatch plan. 0 or less =
        /// submit the whole plan as one command buffer (the old behaviour).
        /// </summary>
        /// <remarks>
        /// 🔴 A SINGLE COMMAND BUFFER FOR A LARGE PLAN LOSES THE DEVICE. MEASURED 2026-09-15: Kokoro
        /// replaying at <c>input_ids[1,360]</c> returned "WebGPU device has been lost and cannot accept
        /// commands" - the GPU watchdog killing one command buffer that ran too long. A 35-token Kokoro
        /// plan is already 3,155 dispatches. The uncaptured path never hit this because WebGPUStream
        /// flushes as it encodes; replay was the one path that did not.
        /// <para>
        /// Ordering is unaffected: command buffers execute in submission order on the same queue.
        /// </para>
        /// </remarks>
        public static int MaxReplayPassesPerSubmit { get; set; } = 512;

        /// <summary>
        /// DIAGNOSTIC: print a .NET stack trace whenever a buffer whose LABEL contains this substring is
        /// destroyed ("*" = every buffer). Null/empty (default) disables it entirely.
        /// </summary>
        /// <remarks>
        /// 🔴 WHY A DESTROY TRACE IS THE ONLY USEFUL ONE. Dawn validates asynchronously: a buffer used
        /// after destruction is reported at the next <c>queue.submit</c>, as
        /// "[Buffer &lt;label&gt;] used in submit while destroyed", and the .NET stack at that point belongs
        /// to whoever happened to synchronize next - an innocent caller. MEASURED 2026-09-04 in the
        /// SpawnDev.AI demo: the error surfaced inside Whisper's captured-plan replay while the buffer had
        /// been destroyed elsewhere entirely. Labels name WHICH buffer; this names WHO freed it.
        /// Settable from a consumer, e.g. <c>WebGPUBackend.TraceBufferDestroy = "Storage#5888"</c>.
        /// </remarks>
        public static string? TraceBufferDestroy { get; set; }
            = Environment.GetEnvironmentVariable("ILGPU_TRACE_BUFFER_DESTROY");

        /// <summary>
        /// When true, kernel dispatches with an identical (pipeline + data-buffer bindings)
        /// signature reuse a cached <c>GPUBindGroup</c> instead of recreating and disposing one
        /// every dispatch. The cache entry owns a stable scalar/lock buffer set whose 256-byte
        /// contents are rewritten on each hit, so correctness is unaffected - a bind group binds
        /// buffers, not their contents. Default OFF.
        ///
        /// Opt in for fixed-shape workloads (e.g. ML fixed-shape decode), where the same kernels
        /// re-dispatch over the same buffers every step: the hit rate approaches 100% after the
        /// first step and eliminates the per-dispatch <c>createBindGroup</c> + <c>destroy</c>
        /// churn that dominates the per-step GPU floor. Safe reuse assumes the consumer
        /// <c>Synchronize</c>s between successive dispatches of the same signature (the fixed-shape
        /// decode loop syncs every step), so an owned scalar buffer is never rewritten while a
        /// prior dispatch still reads it. Call <see cref="WebGPUAccelerator.ClearBindGroupCache"/>
        /// when the backing buffer set changes (e.g. generation teardown) to release cached groups
        /// and their owned buffers.
        /// </summary>
        public static bool EnableBindGroupCaching { get; set; } = false;

        /// <summary>
        /// Plain (uncaptured) dispatches are recorded as numeric records and submitted in ONE .NET-&gt;JS crossing
        /// per flush, where the bind groups are created and every pass is encoded (wwwroot/webgpuDispatchPlan.js
        /// <c>submitBatch</c>). True by default; the per-dispatch path is still used under dispatch-plan capture
        /// and bind-group caching, and until the helper script has loaded.
        /// </summary>
        /// <remarks>
        /// The per-dispatch path paid ~360 us of host time per kernel (MEASURED 2026-09-30, DAv3 Small 518 on an
        /// RTX 4070: 1,722 dispatches, ~620 ms of a warm uncaptured forward whose whole budget in Transformers.js
        /// is 61 ms). Most of it was <c>createBindGroup</c>, and the cost there is not Dawn: SpawnJS builds a
        /// nested .NET object in JS one property <c>Set</c> per member, so a bind-group descriptor (layout, an
        /// entries array, a resource object per entry) is ~40 crossings. Here every GPU object is named by its
        /// SpawnJS hold id, the records live in a pinned <c>double[]</c> passed as a zero-copy Float64Array, and
        /// the scalar-param uploads ride along in one byte arena - so the host does one crossing per flush.
        /// </remarks>
        public static bool EnableDispatchBatching { get; set; } = true;

        /// <summary>
        /// True: a kernel's pipeline that is not built yet is built in the background (<c>createComputePipelineAsync</c>) and the
        /// dispatch batches that use it are queued until it is ready, while the host keeps recording; every new pipeline of a run
        /// builds in parallel. False: a new pipeline is built synchronously, which the browser does inside the GPU queue, one
        /// at a time, at its first use (SD 1.5's first UNet call: nine 0.4-1 s stalls, Lore's Chrome trace 2026-12-11).
        /// Ordering is kept: while queued work is pending, every queue operation on the device (submit, writeBuffer, readbacks,
        /// buffer destroy, ...) waits behind it, including those issued by other code on the same device. Applies to the batched
        /// dispatch path (<see cref="EnableDispatchBatching"/>), not while a dispatch plan is being captured, and not to kernels
        /// with dynamic shared memory (their pipelines take dispatch-time constants).
        /// </summary>
        /// <remarks>On by default since 5.4.74. MEASURED (Lore, SD 1.5 in Chrome on an RTX 2060, a true first visit: every GPU
        /// cache and the shader store cleared): first UNet call 7,554 -> 3,621 ms, KSampler 34.5 -> 30.6 s (55 pipelines built in
        /// the background, 473 batches queued behind them); a warm return visit unchanged (1,318 vs 1,222 ms).</remarks>
        public static bool DeferPipelineBuilds { get; set; } = true;

        /// <summary>
        /// Computes 64-bit integer arithmetic in 32 bits where only its low 32 bits are read: the element index of a view
        /// access, the offset of a sub-view, a conversion to a 32-bit or narrower integer
        /// (<see cref="global::ILGPU.IR.Transformations.NarrowLowWordArithmetic"/>). Results are identical (the low word
        /// of an add, subtract, multiply, and / or / xor, negate, not and a constant left shift depends only on the low
        /// words of its operands; WGSL already indexes with 32 bits); the shader loses its emulated 64-bit calls for that
        /// arithmetic. True by default; false keeps the 64-bit arithmetic (to compare shader size or speed). While false,
        /// compiles neither read nor write the shader artifact cache (the setting is not part of its key); a kernel an
        /// accelerator has already loaded keeps the shader it was loaded with.
        /// </summary>
        public static bool NarrowInt64LowWordArithmetic { get; set; } = true;

        /// <summary>
        /// WORKAROUND for https://github.com/LostBeard/SpawnDev.ILGPU/issues/10 (upstream:
        /// https://issues.chromium.org/issues/585125915): on an NVIDIA adapter, end the batch (one queue submit, no
        /// wait) right after dispatching a kernel whose WGSL function-scope arrays exceed
        /// <see cref="NvidiaLargeFunctionArrayFlushBytes"/> per invocation. True by default.
        /// </summary>
        /// <remarks>
        /// On an RTX 4070 (Chrome, Edge, Chrome Canary; D3D12), a kernel holding more than 6608 bytes of such arrays per
        /// thread, followed by ANY other dispatch in the same submit, leaves the device to die later, on the next large
        /// kernel, with DXGI_ERROR_DEVICE_HUNG. A submit right after that kernel prevents it (measured; the public test
        /// page https://lostbeard.github.io/webgpu-device-hung-test/ reproduces it). Other GPUs tested and Firefox are
        /// not affected. The cost is one extra submit per such kernel, which are rare. To be removed when the upstream
        /// issue is fixed. Set false to measure, or to check whether a driver / browser still needs it.
        /// </remarks>
        public static bool NvidiaLargeFunctionArrayFlush { get; set; } = true;

        /// <summary>
        /// Per-invocation function-scope array bytes above which <see cref="NvidiaLargeFunctionArrayFlush"/> submits after
        /// the kernel. Default 4096: the edge measured on the RTX 4070 is 6608 bytes (1652 i32 pass, 1653 lose the
        /// device); 4096 leaves a margin for NVIDIA GPUs not tested (TJ 2026-11-12).
        /// </summary>
        public static long NvidiaLargeFunctionArrayFlushBytes { get; set; } = 4096;

        /// <summary>
        /// The batch submit encodes a run of consecutive dispatches into ONE compute pass instead of a pass per dispatch
        /// (wwwroot/webgpuDispatchPlan.js <c>submitBatch</c>), and so does the replay of a captured plan. Ordering is unchanged by the spec: each dispatch in a
        /// compute pass is its own usage scope, so storage writes are visible to the next dispatch as across passes.
        /// True by default; false restores a pass per dispatch (the A/B arm).
        /// </summary>
        public static bool BatchSinglePass { get; set; } = true;

        /// <summary>
        /// Under record batching, the per-dispatch scalar buffers (packed scalars, view strides, struct scalars) are
        /// 256-byte SLOTS of two per-stream arena buffers instead of pooled buffers: slot k of a batch is the k-th
        /// scalar binding, so the whole batch's scalars go up in one <c>writeBuffer</c> per arena instead of one per
        /// binding, and a dispatch sequence that repeats (a model's forward, frame after frame) binds the SAME
        /// buffer/offset pairs every time - which is what lets <see cref="BatchBindGroupReuse"/> hit. Two arenas
        /// because struct scalars are declared <c>read_write</c> and strides/packed scalars <c>read</c>, and WebGPU
        /// rejects one buffer bound both ways in a dispatch. True by default; false restores the pooled buffers.
        /// </summary>
        public static bool BatchScalarArena { get; set; } = true;

        /// <summary>Scalar-arena slots handed out since start: [0] read arena (packed scalars, strides), [1] read_write
        /// arena (struct scalars). Diagnostic - lets a test prove a path really went through the arena.</summary>
        public static readonly long[] ScalarArenaSlotsUsed = new long[2];

        /// <summary>Times an arena overflowed mid-batch (the batch was submitted early and the arena regrown).</summary>
        public static long ScalarArenaOverflows;

        /// <summary>
        /// The batch submit's bind-group cache counters (<see cref="BatchBindGroupReuse"/>): cumulative hits and misses
        /// on this page, read from the dispatch helper. (0, 0) before the helper is loaded.
        /// </summary>
        public static (long Hits, long Misses) BatchBindGroupCounters
        {
            get
            {
                using var plan = SpawnDev.SpawnJS.SpawnJSRuntime.Instance.GlobalThis?.JSRef?.Get<SpawnDev.SpawnJS.SpawnJSObjectReference?>("ilgpuWebGPUPlan");
                if (plan == null || !plan.Has("bgHits")) return (0, 0);
                return ((long)plan.Get<double>("bgHits"), (long)plan.Get<double>("bgMisses"));
            }
        }

        /// <summary>
        /// The batch submit keeps the bind groups it creates, keyed by layout + every entry's (binding, buffer,
        /// offset, size), and reuses one when the same descriptor recurs instead of calling <c>createBindGroup</c>
        /// again. A bind group is immutable and names buffers by identity, and SpawnJS hold ids are never reused, so
        /// an equal key IS an equal bind group. Pays off with <see cref="BatchScalarArena"/>: pooled scalar buffers come
        /// back in a different order every flush, so their keys rarely repeat. True by default.
        /// </summary>
        public static bool BatchBindGroupReuse { get; set; } = true;

        /// <summary>
        /// DIAGNOSTIC ABLATION - RESULTS ARE GARBAGE WHILE NON-ZERO. Makes the JS batch submit skip part of its work so a
        /// workload timed with it isolates that part's cost (JS timers are too coarse to time ~800 small calls one by
        /// one): 2 = skip <c>createBindGroup</c> + the dispatch encode (the scalar writes still run), 3 = skip the whole
        /// submit; 2 minus 3 is the writes' cost. There is deliberately no "skip only the writes" mode: it ran every kernel
        /// on stale loop bounds and HUNG the GPU (DXGI_ERROR_DEVICE_HUNG, 2026-10-01). 0 = off (default); never set it
        /// outside a measurement.
        /// </summary>
        public static int DiagSubmitAblation { get; set; }

        /// <summary>
        /// When true (DEFAULT), the WebGPU dispatch path caches the resolved compute shader per
        /// (compiled-kernel identity + dispatch-config signature), so a re-dispatch of the same kernel
        /// at the same config skips <c>GetOrCreateComputeShader</c> — and therefore its O(WGSL-length)
        /// shader-cache content HASH — every dispatch. The shader resolution is a pure function of
        /// (compiled kernel, dispatch config); the cache key captures every config input that feeds it
        /// (the auto-grouped <c>_ilgpu_user_dim</c> = userDim, the explicit <c>GroupDim</c> that drives
        /// the <c>@workgroup_size</c> patch, and the dynamic-shared-memory element count/size), with the
        /// compiled kernel identity capturing everything else (WGSL, entry point, dynamic-shared overrides).
        /// So a hit returns the exact shader the resolution would have produced — complete by construction.
        /// The cache holds REFERENCES to shaders already owned by the native accelerator's shader cache,
        /// so it adds no GPU resources and needs no eviction. Kill-switch: set false to fall back to the
        /// per-dispatch resolve (e.g. to isolate a suspected shader mismatch). Telemetry:
        /// <see cref="WebGPUAccelerator.ShaderResolveCacheHits"/> / <see cref="WebGPUAccelerator.ShaderResolveCacheMisses"/>.
        /// </summary>
        public static bool EnableShaderResolveCache { get; set; } = true;

        /// <summary>
        /// Diagnostic (default OFF). When true, the WebGPU backend accumulates the wall-time spent in
        /// BOTH GPU-wait surfaces, so a profiled step accounts for ALL GPU-wait rather than just one slice:
        /// <list type="bullet">
        /// <item><description><see cref="WebGPUAcceleratorExtensions.SynchronizeAsync"/>'s
        /// <c>queue.OnSubmittedWorkDone()</c> drain → <see cref="ProfileSyncWaitMs"/> / <see cref="ProfileSyncWaitCount"/>.</description></item>
        /// <item><description>The GPU→CPU readback <c>staging.MapAsync(Read)</c> wait inside
        /// <see cref="WebGPUBuffer{T}"/>'s <c>CopyToHostAsync</c> family → <see cref="ProfileReadbackWaitMs"/> / <see cref="ProfileReadbackWaitCount"/>.</description></item>
        /// </list>
        /// These two surfaces are distinct: when a decode's GPU-wait hides in logits/shape readbacks
        /// (the <c>mapAsync</c> is queued behind prior work) it lands in <see cref="ProfileReadbackWaitMs"/> and
        /// reads ~0 in <see cref="ProfileSyncWaitMs"/>. Capturing both lets a consumer split a step's wall-time
        /// into total-GPU-wait vs .NET-side build/submit and have the slices SUM TO THE MEASURED TOTAL — naming
        /// a bottleneck from only one surface is the partial-profile trap. Reset with
        /// <see cref="ResetDispatchProfiling"/> before the step you want to measure.
        /// </summary>
        public static bool EnableDispatchProfiling { get; set; } = false;

        /// <summary>
        /// GPU timestamps for every EAGER dispatch (outside a dispatch-plan capture / replay): each dispatch gets its own
        /// compute pass with begin / end <c>timestampWrites</c>, resolved at the end of its batch and read back in the
        /// background; <see cref="WebGPUAccelerator.DrainDispatchTimestampsAsync"/> returns (kernel, group size,
        /// workgroups, GPU ns) per dispatch plus a per-kernel total. Only where the device has <c>timestamp-query</c>, and
        /// only on the batched dispatch path (the default; not with <see cref="EnableBindGroupCaching"/>). Costs a pass per
        /// dispatch, a query set and a readback per batch: a profiling switch, off by default. Chrome quantizes timestamps
        /// to 100 microseconds unless it runs with <c>--enable-webgpu-developer-features</c>. (Tuvok, 2026-12-10: LTX-Video's
        /// eager VAE decode was GPU-bound with no way to name the slow kernel.)
        /// </summary>
        public static bool EnableDispatchTimestamps { get; set; } = false;

        /// <summary>Cumulative ms spent in <c>queue.OnSubmittedWorkDone()</c> (the sync-drain GPU-wait surface) while <see cref="EnableDispatchProfiling"/> is on.</summary>
        public static double ProfileSyncWaitMs;

        /// <summary>Number of <c>OnSubmittedWorkDone()</c> GPU drains while <see cref="EnableDispatchProfiling"/> is on.</summary>
        public static long ProfileSyncWaitCount;

        /// <summary>Cumulative ms spent in the GPU→CPU readback <c>staging.MapAsync(Read)</c> wait (the OTHER GPU-wait
        /// surface, distinct from <see cref="ProfileSyncWaitMs"/>) while <see cref="EnableDispatchProfiling"/> is on.</summary>
        public static double ProfileReadbackWaitMs;

        /// <summary>Number of GPU→CPU readback <c>MapAsync(Read)</c> waits while <see cref="EnableDispatchProfiling"/> is on.</summary>
        public static long ProfileReadbackWaitCount;

        /// <summary>Bytes copied GPU->CPU by those readbacks (the staging copy size, 4-byte padded) while
        /// <see cref="EnableDispatchProfiling"/> is on. A partial read must cost its range, not the buffer.</summary>
        public static long ProfileReadbackBytes;

        // ── CPU-prologue phase timers (the per-dispatch .NET build/submit work in RunKernel) ──
        // The GPU-wait surfaces above measure where the GPU blocks; these measure where the CPU
        // spends time BUILDING each dispatch. Their sum across a step is the directly-measured CPU
        // prologue cost — the slice that shows up as the (forward − GPU-wait − readback) RESIDUAL in
        // a consumer's step timing. Splitting it into phases turns that residual into measured slices
        // and points at which phase to optimize (e.g. fixed-shape decode re-runs a byte-identical
        // prologue every step). All accumulate only while <see cref="EnableDispatchProfiling"/> is on.

        /// <summary>Cumulative ms in the per-dispatch SHADER-RESOLVE phase (override-constant build,
        /// runtime <c>@workgroup_size</c> regex patch, and <c>GetOrCreateComputeShader</c> lookup) — O(WGSL length),
        /// constant for a fixed (kernel + config). While <see cref="EnableDispatchProfiling"/> is on.</summary>
        public static double ProfileCpuShaderResolveMs;

        /// <summary>Cumulative ms in the per-dispatch ARG-PREP phase (arg flatten/expand, per-view reflection,
        /// scalar packing, bind-group ENTRY build, and storage-aliasing check) — O(args/bindings), but NOT the
        /// <c>CreateBindGroup</c> call itself (that is <see cref="ProfileCpuBindGroupMs"/>). While <see cref="EnableDispatchProfiling"/> is on.</summary>
        public static double ProfileCpuArgBuildMs;

        /// <summary>Cumulative ms in the per-dispatch BIND-GROUP-RESOLVE phase (the cache-hit lookup or
        /// <c>device.CreateBindGroup</c> + workgroup-count math) — splits the JS-interop bind-group cost out of
        /// <see cref="ProfileCpuArgBuildMs"/> so the CPU arg-processing vs the GPU object creation are separated.
        /// While <see cref="EnableDispatchProfiling"/> is on.</summary>
        public static double ProfileCpuBindGroupMs;

        /// <summary>Cumulative ms in the RAW <c>device.CreateBindGroup</c> call only - a SUBSET of
        /// <see cref="ProfileCpuBindGroupMs"/>. While <see cref="EnableDispatchProfiling"/> is on.</summary>
        /// <remarks>
        /// "Bind group" names a PHASE, not a cause, and the two halves have completely different fixes.
        /// The remainder (<c>ProfileCpuBindGroupMs - ProfileCpuBindGroupCreateMs</c>) is descriptor and
        /// entry-array churn on the .NET/interop side, which pooling can remove; this counter is the
        /// driver call, which can only be avoided by caching the group or issuing fewer dispatches.
        /// Splitting them is what stops "the bind-group phase is slow" turning into a guess about which.
        /// </remarks>
        public static double ProfileCpuBindGroupCreateMs;

        /// <summary>Cumulative ms in the per-dispatch ENCODE phase (compute-pass encode + dispatch-record bookkeeping).
        /// While <see cref="EnableDispatchProfiling"/> is on.</summary>
        public static double ProfileCpuEncodeMs;

        /// <summary>Profiling (gated by <see cref="EnableDispatchProfiling"/>): host ms inside the record batch's single
        /// submit crossing (JS bind-group creation + encoding + queue.submit), and how many batches were submitted.</summary>
        public static double ProfileBatchSubmitMs;
        /// <summary>See <see cref="ProfileBatchSubmitMs"/>.</summary>
        public static long ProfileBatchSubmitCount;
        /// <summary>Profiling: managed bytes allocated inside RunKernel (entry to end of encode) - GC pressure per dispatch.</summary>
        public static long ProfileCpuAllocBytes;
        /// <summary>Profiling: <see cref="ProfileCpuAllocBytes"/> split by phase [shader, args, bindGroup, encode].</summary>
        public static readonly long[] ProfileCpuAllocByPhase = new long[4];
        /// <summary>Profiling: the "args" phase split [expand + scalar-manifest lookup, view bindings, scalar pack + upload + checks].
        /// A direct launch (<see cref="DirectLaunch"/>) has no such steps: all of its time after the shader is in the second.</summary>
        public static readonly double[] ProfileCpuArgsSplitMs = new double[3];
        /// <summary>Profiling: WHO submitted each record batch (a short caller chain), counted - small batches mean
        /// something is flushing the stream between dispatches. Filled only with <see cref="ProfileSubmitCallers"/>.</summary>
        public static readonly Dictionary<string, int> ProfileBatchSubmitCallers = new();
        /// <summary>
        /// Profiling: also record the caller of every submit (<see cref="ProfileBatchSubmitCallers"/>). Off by default: it takes a stack trace
        /// per submit, which is slow in interpreted .NET and lands in the time of whatever code submitted, not in
        /// <see cref="ProfileBatchSubmitMs"/>. Do not read times from a run with this on.
        /// </summary>
        public static bool ProfileSubmitCallers { get; set; }

        /// <summary>Number of dispatches that recorded CPU-prologue phase timings while <see cref="EnableDispatchProfiling"/> is on.</summary>
        public static long ProfileCpuDispatchCount;

        /// <summary>Resets ALL dispatch-profiling counters — the sync-drain (<see cref="ProfileSyncWaitMs"/>,
        /// <see cref="ProfileSyncWaitCount"/>) and readback (<see cref="ProfileReadbackWaitMs"/>,
        /// <see cref="ProfileReadbackWaitCount"/>) GPU-wait surfaces AND the CPU-prologue phase timers
        /// (<see cref="ProfileCpuShaderResolveMs"/>, <see cref="ProfileCpuArgBuildMs"/>,
        /// <see cref="ProfileCpuEncodeMs"/>, <see cref="ProfileCpuDispatchCount"/>).</summary>
        public static void ResetDispatchProfiling()
        {
            ProfileSyncWaitMs = 0;
            ProfileSyncWaitCount = 0;
            ProfileReadbackWaitMs = 0;
            ProfileReadbackWaitCount = 0;
            ProfileReadbackBytes = 0;
            ProfileCpuShaderResolveMs = 0;
            ProfileCpuArgBuildMs = 0;
            ProfileCpuBindGroupMs = 0;
            ProfileCpuEncodeMs = 0;
            ProfileCpuDispatchCount = 0;
            ProfileBatchSubmitMs = 0;
            ProfileBatchSubmitCount = 0;
            ProfileCpuAllocBytes = 0;
            System.Array.Clear(ProfileCpuAllocByPhase);
            System.Array.Clear(ProfileCpuArgsSplitMs);
            ProfileBatchSubmitCallers.Clear();
        }

        /// <summary>
        /// When set, every compiled shader is auto-written to {WGSLDumpPath}/{KernelName}.wgsl.
        /// Desktop only — ignored in Blazor WASM (use console.log instead).
        /// </summary>
        public static string? WGSLDumpPath { get; set; }

        /// <summary>
        /// Callback invoked whenever a WGSL shader is compiled.
        /// Parameters: (kernelName, wgslSource, entry).
        /// Set by ShaderDebugService to auto-dump shaders to a user-selected folder.
        /// </summary>
        public static Action<string, string, WGSLEntry>? OnShaderCompiled { get; set; }

        /// <summary>
        /// When true, runs structural validation on generated WGSL before caching.
        /// Catches codegen bugs early (missing entry point, undeclared shared memory,
        /// undefined emulation functions, workgroup_size inconsistencies).
        /// Default true — validation is cheap relative to GPU shader compilation.
        /// </summary>
        public static bool EnableWGSLValidation { get; set; } = true;

        /// <summary>
        /// Writes a message to the console. Caller MUST check <see cref="VerboseLogging"/>
        /// or <see cref="DiagnosticFlags"/> BEFORE constructing the message string
        /// to avoid allocating interpolated strings when logging is disabled.
        /// </summary>
        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
        public static void Log(string message) => Console.WriteLine(message);

        // Pre-compiled patterns for WGSL validation
        private static readonly System.Text.RegularExpressions.Regex s_fnNamePattern =
            new(@"fn\s+(\w+)\s*\(",
                System.Text.RegularExpressions.RegexOptions.Compiled);
        private static readonly System.Text.RegularExpressions.Regex s_sharedVarDeclPattern =
            new(@"var<workgroup>\s+(\w+)\s*:",
                System.Text.RegularExpressions.RegexOptions.Compiled);
        private static readonly System.Text.RegularExpressions.Regex s_sharedVarRefPattern =
            new(@"(?<!var<workgroup>\s+)(shared_\d+)\s*\[",
                System.Text.RegularExpressions.RegexOptions.Compiled);

        /// <summary>
        /// Validates generated WGSL for structural correctness. Catches codegen bugs
        /// that would otherwise surface as cryptic GPU errors or silent failures.
        /// </summary>
        internal static void ValidateWGSL(string wgslSource, string kernelName)
        {
            if (!EnableWGSLValidation) return;

            var errors = new List<string>();

            // 1. Entry point must exist
            if (!wgslSource.Contains("fn main("))
                errors.Add("Missing entry point: 'fn main(' not found");

            // 2. @workgroup_size must exist
            if (!wgslSource.Contains("@workgroup_size("))
                errors.Add("Missing @workgroup_size attribute");

            // 3. Shared memory vars referenced but not declared
            var declaredShared = new HashSet<string>();
            foreach (System.Text.RegularExpressions.Match m in s_sharedVarDeclPattern.Matches(wgslSource))
                declaredShared.Add(m.Groups[1].Value);
            foreach (System.Text.RegularExpressions.Match m in s_sharedVarRefPattern.Matches(wgslSource))
            {
                var refName = m.Groups[1].Value;
                if (!declaredShared.Contains(refName))
                    errors.Add($"Shared memory '{refName}' referenced but not declared");
            }

            // 4. Emulation functions called but not defined
            // Only check if emulation types are used
            if (wgslSource.Contains("emu_i64") || wgslSource.Contains("emu_u64"))
            {
                var definedFns = new HashSet<string>();
                foreach (System.Text.RegularExpressions.Match m in s_fnNamePattern.Matches(wgslSource))
                    definedFns.Add(m.Groups[1].Value);

                // Check common emulation functions that are called
                string[] emuFunctions = { "i64_from_i32", "i64_to_i32", "u64_from_u32", "u64_to_u32",
                    "i64_add", "i64_sub", "i64_mul", "i64_lt", "i64_gt", "i64_le", "i64_ge", "i64_eq",
                    "i64_ne", "i64_shl", "i64_shr", "i64_and", "i64_or", "i64_xor", "i64_neg",
                    "i64_min", "i64_max" };
                foreach (var fn in emuFunctions)
                {
                    if (wgslSource.Contains(fn + "(") && !definedFns.Contains(fn))
                        errors.Add($"Emulation function '{fn}' called but not defined");
                }
            }
            if (wgslSource.Contains("emu_f64") || wgslSource.Contains("f64_"))
            {
                var definedFns = new HashSet<string>();
                foreach (System.Text.RegularExpressions.Match m in s_fnNamePattern.Matches(wgslSource))
                    definedFns.Add(m.Groups[1].Value);

                string[] emuFunctions = { "f64_from_f32", "f64_to_f32", "f64_add", "f64_sub",
                    "f64_mul", "f64_div", "f64_neg", "f64_abs", "f64_lt", "f64_gt", "f64_le",
                    "f64_ge", "f64_eq", "f64_ne", "f64_from_ieee754_bits", "f64_to_ieee754_bits" };
                foreach (var fn in emuFunctions)
                {
                    if (wgslSource.Contains(fn + "(") && !definedFns.Contains(fn))
                        errors.Add($"Emulation function '{fn}' called but not defined");
                }
            }

            if (errors.Count > 0)
            {
                var sb = new StringBuilder();
                sb.Append($"WGSL validation failed for kernel '{kernelName}':");
                foreach (var e in errors)
                    sb.Append($"\n  - {e}");
                var message = sb.ToString();
                if (VerboseLogging) Log($"[WGSLValidation] {message}");
                throw new InvalidOperationException(message);
            }
        }

        #region Instance

        /// <summary>
        /// The configuration options for this backend instance.
        /// </summary>
        public WebGPUBackendOptions Options { get; }

        /// <summary>
        /// Gets the set of WebGPU features enabled on the device.
        /// The WGSL code generator can use this to conditionally emit feature-gated code.
        /// </summary>
        public HashSet<string> EnabledFeatures { get; }

        /// <summary>
        /// Effective F64 emulation mode for this backend. Defaults to <c>Options.F64Emulation</c>
        /// at construction time and can be promoted at runtime via <see cref="WebGPUAccelerator.F64Mode"/>
        /// for callers that need to switch between Dekker and Ozaki without recreating the
        /// backend (e.g. <c>AcceleratorRequirements.RequiresFloat64Strict</c> applied after
        /// the accelerator already exists). Codegen reads this property, so changing it
        /// will affect kernels compiled AFTER the change. Cached compiled kernels still
        /// reflect the mode in effect when they were generated; callers that depend on
        /// re-compilation after a mode flip should clear the kernel cache.
        /// </summary>
        public F64EmulationMode F64Mode
        {
            // An F64EmulationScope of the current async flow wins: it compiles that flow's kernels in its mode without
            // touching the backend's own setting, which other interleaved loads keep using.
            get => F64EmulationScope.Current ?? f64Mode;
            set => f64Mode = value;
        }
        private F64EmulationMode f64Mode;

        /// <summary>
        /// True: the Dekker / Ozaki error-free transforms go through an opaque zero so a reassociating shader compiler cannot
        /// cancel their error terms (<see cref="WebGPUBackendOptions.F64ErrorTermGuard"/>; with the default Auto the
        /// accelerator sets this from the device when it is created). Kernels compiled after a change use the new value; it
        /// is part of the compiled-kernel and shader-artifact cache keys (only when true, so an unguarded device keeps the
        /// keys, and the build-time precompiled shaders, of 5.4.55).
        /// </summary>
        public bool GuardF64ErrorTerms { get; set; }

        /// <summary>
        /// True: the emulated 64-bit integers a loop carries enter it through an opaque zero made from the workgroup number.
        /// Apple's Metal compiler doubles a 64-bit sum in a loop that depends only on constants and buffer contents when
        /// another of the loop's sums is added to once more after it (found 2026-12-16, M4 and M6, plain WGSL). An implicitly
        /// grouped kernel's exit for surplus threads avoids it; an explicitly grouped kernel has none. Set from the
        /// adapter when the accelerator is created (<see cref="IsAppleVendor"/>); part of the compiled-kernel and
        /// shader-artifact cache keys. One OR per carried value before the loop, none in it.
        /// </summary>
        public bool GuardAppleCompiler { get; set; }

        /// <summary>True for an Apple adapter, and for one whose vendor the browser hides (the guard is correct everywhere).</summary>
        public static bool IsAppleVendor(string? vendor) =>
            string.IsNullOrWhiteSpace(vendor) || vendor.Equals("Unknown", StringComparison.OrdinalIgnoreCase)
            || vendor.Contains("apple", StringComparison.OrdinalIgnoreCase);

        /// <summary>The f64 mode (and whether its error terms are guarded) is part of the compiled-kernel cache key: the same
        /// method compiled in two modes is two kernels.</summary>
        public override int KernelCacheVariant => (int)F64Mode | (GuardF64ErrorTerms ? 0x100 : 0) | (NativeF16Unrounded ? 0x200 : 0)
            | (ScalarBackedVec4Shared ? 0 : 0x400) | (GuardAppleCompiler ? 0x800 : 0);

        /// <summary>
        /// A shared array viewed both as 32-bit scalars and as 16-byte 4-lane elements, or holding a 16-byte struct the WGSL
        /// types as a vec4, is declared as a SCALAR array and its 16-byte elements are read and written lane by lane.
        /// WGSL 8.5.1.3: "A write access to a component of a vector may access all of the memory locations associated with
        /// that vector", so lanes of one workgroup vec4 written by different invocations are a data race. Apple's Metal does
        /// exactly that (a lane store is a read-modify-write of the vector: an Apple M6 lost 64-191 of 256 values; the
        /// VecShared_* tests read zeros; SpawnDev.ILGPU.ML's 128x128 linear and flash attention were wrong; BrowserStack
        /// 2026-12-14), and any implementation may. True by default (the spec's rule holds on every device); part of the
        /// compiled-kernel cache key. False brings back the vec4 declaration (one 16-byte workgroup access), correct only
        /// when no two invocations write lanes of one element.
        /// </summary>
        public bool ScalarBackedVec4Shared { get; set; } = true;

        /// <summary>
        /// True: this device's native f16 results are not rounded to f16 (<see cref="WebGPUBackendOptions.NativeF16"/>; with
        /// the default Auto the accelerator sets this from the device when it is created; <see cref="NativeF16Mode.Off"/>
        /// sets it from the start), so <see cref="HasShaderF16"/> is false and <c>Half</c> uses the emulated path, which
        /// rounds explicitly. Kernels compiled after a change use the new value; it is part of the compiled-kernel cache key
        /// (only when true, so a device that rounds keeps the keys it had before).
        /// </summary>
        public bool NativeF16Unrounded { get; set; }

        /// <summary>True if f64 emulation is enabled (Dekker or Ozaki).</summary>
        internal bool EnableF64Emulation => F64Mode != F64EmulationMode.Disabled;

        /// <summary>True if using Ozaki quad-float f64 emulation.</summary>
        internal bool UseOzakiF64Emulation => F64Mode == F64EmulationMode.Ozaki;

        /// <summary>True if using the Ieee binary64 emulation (emu_f64 = the bit pattern as vec2&lt;u32&gt;).</summary>
        internal bool UseIeeeF64Emulation => F64Mode == F64EmulationMode.Ieee;

        /// <summary>The WGSL scalar type of one emu_f64 component: u32 for Ieee, f32 for Dekker / Ozaki.</summary>
        internal string F64ComponentType => UseIeeeF64Emulation ? "u32" : "f32";

        /// <summary>Always true — i64 emulation is required by ILGPU IR.</summary>
        internal bool EnableI64Emulation => true;

        /// <summary>
        /// Test-only switch. When set to <c>true</c> before the WebGPU device is
        /// created, <c>shader-f16</c> is never requested from the adapter and
        /// <see cref="HasShaderF16"/> returns <c>false</c> regardless of the device's
        /// enabled feature set. Forces the WGSL f16 emulation codegen path even on
        /// adapters that expose native <c>shader-f16</c>. Pairs with
        /// <see cref="global::SpawnDev.ILGPU.WebGPU.WebGPUCapabilityContext.Float16Native"/> so consumers can tell
        /// whether they're on the native or emulated path.
        /// Default: <c>false</c>.
        /// </summary>
        public static bool ForceEmulatedF16 { get; set; } = false;

        /// <summary>
        /// Returns true if shader-f16 is enabled, the device rounds its f16 results (<see cref="NativeF16Unrounded"/> false)
        /// AND the test override <see cref="ForceEmulatedF16"/> is not set. False forces the emulation
        /// codegen path (WGSL <c>_f16_to_f32</c> / <c>_f32_to_f16</c> helpers).
        /// </summary>
        public bool HasShaderF16 => !ForceEmulatedF16 && !NativeF16Unrounded && EnabledFeatures.Contains("shader-f16");

        /// <summary>
        /// The <see cref="EnabledFeatures"/> entry for the <c>packed_4x8_integer_dot_product</c> WGSL language
        /// feature. Language features belong to the browser's WGSL compiler (<c>navigator.gpu.wgslLanguageFeatures</c>),
        /// not to the device, so the accelerator adds this entry when it reads them.
        /// </summary>
        public const string PackedInt8DotLanguageFeature = "wgsl:packed_4x8_integer_dot_product";

        /// <summary>
        /// The generated-code key entry of a backend with <see cref="GuardF64ErrorTerms"/> on (guarded Dekker / Ozaki
        /// error-free transforms). Only the guarded state adds it, so an unguarded profile is the one 5.4.55 produced.
        /// Renamed in 5.4.80 (was wgsl:f64-guarded): the precompiler never applied the old one, so every embedded shader was
        /// marked as independent of the guard and a guarded device loaded unguarded code. Those bundles no longer match one.
        /// </summary>
        public const string F64GuardedFeature = "wgsl:f64-guarded-v2";

        /// <summary>The generated-code key entry of a backend with <see cref="GuardAppleCompiler"/> on.</summary>
        public const string AppleGuardFeature = "wgsl:apple-loop-guard";

        /// <summary>
        /// Test-only switch. While <c>true</c>, kernels compiled from then on do not use the
        /// <c>packed_4x8_integer_dot_product</c> language feature:
        /// <see cref="global::ILGPU.IntrinsicMath.Dot4I8Packed(uint, uint, int)"/> / <c>Dot4U8Packed</c> compile to their
        /// shift / mask expansion (clear the kernel caches to recompile). An accelerator created while it is set
        /// reports <see cref="global::ILGPU.Runtime.CapabilityContext.PackedInt8DotProduct"/> false.
        /// Default: <c>false</c>.
        /// </summary>
        public static bool ForceEmulatedPackedInt8Dot { get; set; } = false;

        /// <summary>
        /// True if the WGSL compiler has <c>dot4I8Packed</c> / <c>dot4U8Packed</c> (the
        /// <c>packed_4x8_integer_dot_product</c> language feature) and <see cref="ForceEmulatedPackedInt8Dot"/> is not set.
        /// </summary>
        public bool HasPackedInt8Dot => !ForceEmulatedPackedInt8Dot && EnabledFeatures.Contains(PackedInt8DotLanguageFeature);

        /// <summary>Returns true if subgroups are enabled and not force-disabled by options.</summary>
        public bool HasSubgroups => !Options.ForceDisableSubgroups && EnabledFeatures.Contains("subgroups");

        /// <summary>Returns true if timestamp queries are enabled.</summary>
        public bool HasTimestampQuery => EnabledFeatures.Contains("timestamp-query");

        /// <summary>
        /// The device's maximum invocations per workgroup. Set by the accelerator after
        /// initialization. Used as the default @workgroup_size for explicitly grouped
        /// kernels that don't specify one via KernelSpecialization.
        /// </summary>
        public int? DefaultMaxWorkgroupSize { get; set; }

        /// <summary>
        /// The device's warp/subgroup size (WebGPU = 32). Set by the accelerator after init to the
        /// owning accelerator's <see cref="global::ILGPU.Runtime.Accelerator.WarpSize"/>, so the runtime
        /// shader-cache profile (<see cref="ProfileForThisBackend"/>) computes the SAME WarpSize as
        /// <see cref="CapabilityProfiles.FromAccelerator"/> at registration time - otherwise the
        /// lookup key (warp=1) never matches a registered/precompiled artifact's key (warp=32).
        /// </summary>
        public int DeviceWarpSize { get; set; } = 1;

        /// <summary>
        /// Creates a new WebGPU backend with default options.
        /// </summary>
        /// <param name="context">The ILGPU context.</param>
        public WebGPUBackend(Context context)
            : this(context, WebGPUBackendOptions.Default, new HashSet<string>())
        {
        }

        /// <summary>
        /// Creates a new WebGPU backend with the specified options.
        /// </summary>
        /// <param name="context">The ILGPU context.</param>
        /// <param name="options">The backend configuration options.</param>
        public WebGPUBackend(Context context, WebGPUBackendOptions options)
            : this(context, options, new HashSet<string>())
        {
        }

        /// <summary>
        /// Creates a new WebGPU backend with the specified options and enabled device features.
        /// </summary>
        /// <param name="context">The ILGPU context.</param>
        /// <param name="options">The backend configuration options.</param>
        /// <param name="enabledFeatures">The set of WebGPU features enabled on the device.</param>
        public WebGPUBackend(Context context, WebGPUBackendOptions options, HashSet<string> enabledFeatures)
            : base(
                  context,
                  new WebGPUCapabilityContext(),
                  BackendTypeWebGPU,
                  new WebGPUArgumentMapper(context))
        {
            Options = options ?? WebGPUBackendOptions.Default;
            F64Mode = Options.F64Emulation;
            // Auto starts unguarded (offline generation and precompiled manifests are unguarded); WebGPUAccelerator.CreateAsync
            // turns it on for a device whose compiler breaks the unguarded transforms (WebGPUF64ReassociationProbe).
            GuardF64ErrorTerms = Options.F64ErrorTermGuard == F64ErrorTermGuard.On;
            // Auto starts native (where the adapter offers shader-f16); WebGPUAccelerator.CreateAsync switches a device whose
            // f16 results are not rounded to the emulated path (the same probe). Off: emulated from the start.
            NativeF16Unrounded = Options.NativeF16 == NativeF16Mode.Off;
            EnabledFeatures = enabledFeatures ?? new HashSet<string>();

            // BEFORE InitIntrinsicProvider: the provider SNAPSHOTS the registered implementations, so anything
            // registered after it never reaches this backend's IR passes (RegisterMathIntrinsics' redirects only
            // take effect for a SECOND backend on the same Context - a known inconsistency, left as is here).
            RegisterExactRemainder();
            RegisterPackedDot();
            RegisterSoftFusedMultiplyAdd();
            // accurate exp / tanh / sinh / cosh / pow / atan2 (BrowserAccurateMath) unless MathMode.Fast: BEFORE the provider snapshot
            if (Context.Properties.MathMode < global::ILGPU.MathMode.Fast)
                BrowserAccurateMath.Register(GetIntrinsicManager(Context), m => new WebGPUIntrinsic(m, IntrinsicImplementationMode.Redirect));
            InitIntrinsicProvider();
            RegisterMathIntrinsics();

            InitializeKernelTransformers(builder =>
            {
                // A helper taking a pointer/view must never survive as a call: the fn-def generator cannot
                // marshal addresses (it typed a LocalMemory view ptr<storage> and Tint rejected the shader -
                // InlineAddressParameterCalls). Inline them past the Inliner's budget, then tidy the CFG.
                // Budget survivors too, and the implementations of reductions and scans, with ONE workgroup array per
                // helper for all its copies (a copy for each blew radix sort past 32 KB).
                // .Empty: run on every method, not only ones an earlier pass flagged.
                builder.Add(Transformer.Create(
                    TransformerConfiguration.Empty,
                    // WGSL cannot implement assertions or debug output (the generator emits nothing for them), but their
                    // operands - emulated-i64 index/length compares from every ArrayView access - stayed alive as dead
                    // assignments (32-47 % of the TRELLIS.2 attention/gemm shaders). DeadCodeElimination below drops them.
                    new RemoveDebugOperations(),
                    // WGSL has no memory fence, only barriers that all threads of a group reach
                    new RemoveFencesWithoutAtomics(),
                    // Accelerator.CurrentType -> WebGPU, with its compares folded, so the UnreachableCodeElimination below
                    // drops the other backends' branches (`if (CudaAsm.IsSupported) { CudaAsm.Emit(...) } else { ... }`).
                    // Without it the value reached the generator, which has no code for it: the kernel did not compile.
                    // Only the accelerator type: the generator implements the warp size, the pointer casts and the
                    // alignment operations itself (debug operations are gone with RemoveDebugOperations above).
                    new BrowserAcceleratorSpecializer(AcceleratorType.WebGPU, PointerType),
                    new InlineAddressParameterCalls(inlineBudgetSurvivors: true, keepGlobalViewCalls: true),
                    // A call inlined here ran past SSA construction: a struct whose address it took (`this` of a struct
                    // method, a `ref` argument) is still an alloca, and a struct alloca holding a view cannot be a WGSL
                    // var (the view field came out as an i32 and was then indexed: naga "Invalid sub-access into type",
                    // 2026-10-29, Codecs CELT band decode with CeltModeGpu.EBandsOf calls past the inlining budget).
                    new SSAConstruction(),
                    new RedundantPhiElimination(),
                    // `fixed int V[4]` and inline arrays in a local structure, with an index: they become arrays of the kernel.
                    new LowerStructureArrays(),
                    new LowerStructures(),
                    // A call inlined above can turn a branch condition into a constant (SSA of a getter on
                    // `default(T)`); fold it before codegen (Tuvok's `if (default(TStruct).Flag)`, 2026-11-09).
                    new UnreachableCodeElimination(),
                    new SimplifyControlFlow(),
                    // `var t = a; a = b; b = t;` with two arrays of the kernel: they become one, and its part is chosen.
                    new MergeChosenArrays(),
                    // Working memory taken as bytes and cast (GroupExtensions.RadixSort): WGSL has no other view of an array.
                    new TypeSharedBytes(),
                    // `*(int*)((byte*)p + 4)`, `p++`: there is no pointer arithmetic; from the bytes follow index and field.
                    new LowerPointerArithmetic(),
                    // `ref (c ? ref a[i] : ref a[j])`: WGSL has no pointer variables; the index is chosen instead.
                    new ChooseElementIndices(),
                    // `v = c ? a : b` with different buffers or shared arrays: a branch for each of them where v is used. The
                    // code generator has a way of its own for parts of one view (_chosenViewRoots).
                    new BranchOnChosenMemory(minimum: 2),
                    // `view[(long)u]` with a uint is indexed with 32 bits, as with an int.
                    new ShortenElementIndices(),
                    // 64-bit integers are emulated here (a library function per operation, inlined by the D3D shader
                    // compiler): index arithmetic done in `long` whose low word is all that is read - a view index, a
                    // sub-view offset, an (int) cast - is computed in i32 instead (NarrowLowWordArithmetic). The dead
                    // 64-bit originals go with the elimination below.
                    new NarrowLowWordArithmetic(narrowViewIndices: true, () => NarrowInt64LowWordArithmetic),
                    new DeadCodeElimination()));
            });

            // Hard reference for bundling
            _ = typeof(XMath);
        }


        #endregion

        #region Properties

        /// <summary>
        /// Returns the associated argument mapper.
        /// </summary>
        public new WebGPUArgumentMapper ArgumentMapper =>
            base.ArgumentMapper as WebGPUArgumentMapper;


        #endregion

        #region Methods

        /// <summary>
        /// Gets the intrinsic manager via reflection as it is internal.
        /// </summary>
        /// <summary>
        /// The IR multiply-add (Math(F).FusedMultiplyAdd) rounds ONCE. WGSL fma() does not promise it (the spec lets it round the product),  so an f32 multiply-add compiles
        /// <see cref="SoftFma.FusedMultiplyAddF32Integer"/> (integer arithmetic only, which no shader compiler
        /// contracts), bit-identical to .NET. MultiplyAddEstimate keeps the fast WGSL fma(). Emulated f64 is not IEEE
        /// binary64, so its multiply-add stays the f64 helper. Registered BEFORE InitIntrinsicProvider.
        /// </summary>
        private void RegisterSoftFusedMultiplyAdd()
        {
            GetIntrinsicManager(Context).RegisterTernaryArithmetic(
                global::ILGPU.IR.Values.TernaryArithmeticKind.MultiplyAdd,
                BasicValueType.Float32,
                new WebGPUIntrinsic(
                    typeof(SoftFma).GetMethod(nameof(SoftFma.FusedMultiplyAddF32Integer))!,
                    IntrinsicImplementationMode.Redirect));
        }

        private static IntrinsicImplementationManager GetIntrinsicManager(Context context)
        {
            var prop = typeof(Context).GetProperty("IntrinsicManager", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
            if (prop == null) throw new InvalidOperationException("Could not find IntrinsicManager property on Context.");
            var manager = (IntrinsicImplementationManager)prop.GetValue(context);
            FixIntrinsicManager(manager);
            return manager;
        }

        private static void FixIntrinsicManager(IntrinsicImplementationManager manager)
        {
            try
            {
                var mgrType = typeof(IntrinsicImplementationManager);
                var containersField = mgrType.GetField("containers", BindingFlags.Instance | BindingFlags.NonPublic);
                if (containersField == null) return;

                var containers = (Array)containersField.GetValue(manager);
                int webGpuIndex = (int)BackendTypeWebGPU;

                // Check if we need to resize or initialize
                if (webGpuIndex >= containers.Length || containers.GetValue(webGpuIndex) == null)
                {
                    // We need to fix it.
                    // Get BackendContainer type
                    var containerType = mgrType.GetNestedType("BackendContainer", BindingFlags.NonPublic);
                    var createMethod = containerType.GetMethod("Create", BindingFlags.Static | BindingFlags.Public);

                    if (webGpuIndex >= containers.Length)
                    {
                        if (VerboseLogging) Log($"WebGPU: Resizing IntrinsicManager containers from {containers.Length} to {webGpuIndex + 1}");
                        var newContainers = Array.CreateInstance(containerType, webGpuIndex + 1);
                        Array.Copy(containers, newContainers, containers.Length);
                        containers = newContainers;
                        containersField.SetValue(manager, containers);
                    }

                    // Initialize the slot
                    // Since it's a struct, it might be "not null" but default initialized (null matchers)
                    // We can check if matchers field is null to confirm initialization is needed?
                    // Actually, let's just create a new one and set it, to be safe.
                    // But array of structs... setting the value boxes it.
                    // Array.SetValue works for structs.

                    var newContainer = createMethod.Invoke(null, null);
                    containers.SetValue(newContainer, webGpuIndex);
                    if (VerboseLogging) Log("WebGPU: Initialized BackendContainer for WebGPU.");
                }
                else
                {
                    // Check if matchers are initialized (it's a struct, so the array entry isn't null, but its fields might be)
                    var containerType = mgrType.GetNestedType("BackendContainer", BindingFlags.NonPublic);
                    var container = containers.GetValue(webGpuIndex);
                    var matchersField = containerType.GetField("matchers", BindingFlags.Instance | BindingFlags.NonPublic);
                    var matchers = matchersField.GetValue(container);
                    if (matchers == null)
                    {
                        if (VerboseLogging) Log("WebGPU: BackendContainer found but uninitialized. Re-initializing.");
                        var createMethod = containerType.GetMethod("Create", BindingFlags.Static | BindingFlags.Public);
                        var newContainer = createMethod.Invoke(null, null);
                        containers.SetValue(newContainer, webGpuIndex);
                    }
                }
            }
            catch (Exception ex)
            {
                if (VerboseLogging) Log($"WebGPU: Error fixing IntrinsicManager: {ex}");
            }
        }

        private void RegisterIntrinsic(MethodInfo method, WGSLIntrinsic.Handler handler)
        {
            if (method == null)
            {
                if (VerboseLogging) Log("WebGPU: Skipping invalid intrinsic method (null)");
                return;
            }
            if (VerboseLogging) Log($"WebGPU: Registering Intrinsic: {method.DeclaringType.Name}.{method.Name}");
            GetIntrinsicManager(Context).RegisterMethod(
                method,
                new WebGPUIntrinsic(
                    handler.Method,
                    IntrinsicImplementationMode.GenerateCode));
        }

        private void RegisterIntrinsic([DynamicallyAccessedMembers(global::ILGPU.Util.TrimmingAnnotations.PublicMethods)] Type type, string methodName, WGSLIntrinsic.Handler handler)
        {
            var methods = type.GetMethods(BindingFlags.Public | BindingFlags.Static)
                .Where(m => m.Name == methodName);

            bool found = false;
            foreach (var method in methods)
            {
                found = true;
                RegisterIntrinsic(method, handler);
            }
            if (!found)
            {
                if (VerboseLogging) Log($"WebGPU: Intrinsic not found: {type.Name}.{methodName}");
            }
        }

        private void RegisterRedirect(MethodInfo original, MethodInfo target)
        {
            if (original == null || target == null) return;
            if (VerboseLogging) Log($"WebGPU: Redirecting {original.DeclaringType.Name}.{original.Name} -> {target.DeclaringType.Name}.{target.Name}");
            GetIntrinsicManager(Context).RegisterMethod(
                original,
                new WebGPUIntrinsic(
                    target,
                    IntrinsicImplementationMode.Redirect));
        }

        /// <summary>
        /// <see cref="IntrinsicMath.Dot4I8Packed(uint, uint, int)"/> / <see cref="IntrinsicMath.Dot4U8Packed(uint, uint, uint)"/>:
        /// <c>dot4I8Packed</c> / <c>dot4U8Packed</c> when the WGSL compiler has them, the expansion otherwise (one
        /// handler each; it reads <see cref="HasPackedInt8Dot"/> per kernel). Called before InitIntrinsicProvider.
        /// </summary>
        private void RegisterPackedDot()
        {
            RegisterIntrinsic(typeof(IntrinsicMath).GetMethod(nameof(IntrinsicMath.Dot4I8Packed))!, WGSLCodeGenerator.GenerateDot4I8Packed);
            // the accurate math's error-free transforms keep their rounded values on a reassociating compiler
            RegisterIntrinsic(typeof(IntrinsicMath.Accurate).GetMethod(nameof(IntrinsicMath.Accurate.Keep))!, WGSLCodeGenerator.GenerateKeep);
            RegisterIntrinsic(typeof(IntrinsicMath).GetMethod(nameof(IntrinsicMath.Dot4U8Packed))!, WGSLCodeGenerator.GenerateDot4U8Packed);
        }

        /// <summary>
        /// Float <c>%</c> through <see cref="global::ILGPU.FloatRemainder"/>: the exact truncated remainder C#
        /// defines. The native lowering was <c>x - y * trunc(x / y)</c>, which is not exact - 0.3f % 0.1f gave 0 and
        /// 1e30f % 3.3f gave 0 (2026-10-01). Float64 is the emulated double-float type here and keeps its own f64_rem.
        /// </summary>
        private void RegisterExactRemainder()
        {
            var manager = GetIntrinsicManager(Context);
            manager.RegisterBinaryArithmetic(global::ILGPU.IR.Values.BinaryArithmeticKind.Rem, BasicValueType.Float32,
                new WebGPUIntrinsic(((System.Func<float, float, float>)global::ILGPU.FloatRemainder.Rem).Method, IntrinsicImplementationMode.Redirect));
            manager.RegisterMethod(((System.Func<float, float, float>)global::ILGPU.Algorithms.XMath.IEEERemainder).Method,
                new WebGPUIntrinsic(((System.Func<float, float, float>)global::ILGPU.FloatRemainder.IEEERemainder).Method, IntrinsicImplementationMode.Redirect));
        }

        [UnconditionalSuppressMessage("Trimming", "IL2060", Justification = "Closes a public generic math method over typeof(float). A primitive needs nothing preserved, and the generic math methods matched here declare no DynamicallyAccessedMembers requirement.")]
        private void RegisterMathIntrinsics()
        {
            var t = typeof(WebGPUIntrinsics);

            // Helpers to register: 1. Redirect Original -> Wrapper, 2. Handler for Wrapper
            void Reg(MethodInfo original, MethodInfo wrapper, WGSLIntrinsic.Handler handler)
            {
                if (original == null) return;
                // EXPERIMENT: Direct Registration to bypass potentially broken Redirect
                RegisterRedirect(original, wrapper);
                RegisterIntrinsic(wrapper, handler);
            }

            void RegAll([DynamicallyAccessedMembers(global::ILGPU.Util.TrimmingAnnotations.PublicMethods)] Type type, string name, WGSLIntrinsic.Handler handler)
            {
                var methods = type.GetMethods(BindingFlags.Public | BindingFlags.Static)
                    .Where(m => m.Name == name);

                foreach (var m in methods)
                {
                    MethodInfo target = m;
                    if (m.IsGenericMethod)
                    {
                        var gArgs = m.GetGenericArguments();
                        if (gArgs.Length == 1)
                        {
                            try { target = m.MakeGenericMethod(typeof(float)); } catch { continue; }
                        }
                        else
                        {
                            continue;
                        }
                    }

                    var pTypes = target.GetParameters().Select(p => p.ParameterType).ToArray();

                    // FIX: Use GetMethod with types to avoid AmbiguousMatchException
                    var wrapper = t.GetMethod(
                        name,
                        BindingFlags.Public | BindingFlags.Static,
                        null,
                        pTypes, // Explicitly pass parameter types
                        null);

                    if (wrapper != null)
                    {
                        if (VerboseLogging) Log($"WebGPU: Mapping {type.Name}.{name}({string.Join(",", pTypes.Select(pt => pt.Name))}) to {t.Name}.{name}");
                        Reg(target, wrapper, handler);
                    }
                    else
                    {
                        // Debug log for missing wrapper
                        var pTypeNames = string.Join(", ", pTypes.Select(pt => pt.Name));
                        if (VerboseLogging) Log($"WebGPU: Missing wrapper for {type.Name}.{name}({pTypeNames})");
                    }
                }
            }

            // Unary
            RegAll(typeof(Math), "Abs", WGSLCodeGenerator.GenerateAbs);
            RegAll(typeof(MathF), "Abs", WGSLCodeGenerator.GenerateAbs);

            RegAll(typeof(Math), "Sign", WGSLCodeGenerator.GenerateSign);
            RegAll(typeof(MathF), "Sign", WGSLCodeGenerator.GenerateSign);

            RegAll(typeof(Math), "Round", WGSLCodeGenerator.GenerateRound);
            RegAll(typeof(MathF), "Round", WGSLCodeGenerator.GenerateRound);

            RegAll(typeof(Math), "Truncate", WGSLCodeGenerator.GenerateTruncate);
            RegAll(typeof(MathF), "Truncate", WGSLCodeGenerator.GenerateTruncate);

            // Binary
            RegAll(typeof(Math), "Atan2", WGSLCodeGenerator.GenerateAtan2);
            RegAll(typeof(MathF), "Atan2", WGSLCodeGenerator.GenerateAtan2);

            RegAll(typeof(Math), "Max", WGSLCodeGenerator.GenerateMax);
            RegAll(typeof(MathF), "Max", WGSLCodeGenerator.GenerateMax);

            RegAll(typeof(Math), "Min", WGSLCodeGenerator.GenerateMin);
            RegAll(typeof(MathF), "Min", WGSLCodeGenerator.GenerateMin);

            RegAll(typeof(Math), "Pow", WGSLCodeGenerator.GeneratePow);
            RegAll(typeof(MathF), "Pow", WGSLCodeGenerator.GeneratePow);

            // Ternary. (Math.Max used to be registered to GenerateClamp here, which turned a
            // two-argument Max into a three-argument clamp.)
            RegAll(typeof(Math), "Clamp", WGSLCodeGenerator.GenerateClamp);
            RegAll(typeof(MathF), "Clamp", WGSLCodeGenerator.GenerateClamp);

            RegAll(typeof(Math), "FusedMultiplyAdd", WGSLCodeGenerator.GenerateFusedMultiplyAdd);
            RegAll(typeof(MathF), "FusedMultiplyAdd", WGSLCodeGenerator.GenerateFusedMultiplyAdd);

            // Register IntrinsicMath methods - these are the targets of RemappedIntrinsics
            // Math.Abs(int) -> IntrinsicMath.Abs(int) during compilation, so we need handlers for IntrinsicMath
            RegAll(typeof(IntrinsicMath), "Abs", WGSLCodeGenerator.GenerateAbs);
            RegAll(typeof(IntrinsicMath), "Min", WGSLCodeGenerator.GenerateMin);
            RegAll(typeof(IntrinsicMath), "Max", WGSLCodeGenerator.GenerateMax);
            // Register XMath functions from ILGPU.Algorithms
            try
            {
                var xmathType = Type.GetType("ILGPU.Algorithms.XMath, ILGPU.Algorithms");
                if (xmathType != null)
                {
                    RegAll(xmathType, "Rsqrt", WGSLCodeGenerator.GenerateRsqrt);
                    RegAll(xmathType, "Rcp", WGSLCodeGenerator.GenerateRcp);
                    if (VerboseLogging) Log("WebGPU: Registered XMath intrinsics (Rsqrt, Rcp)");
                }
                else
                {
                    if (VerboseLogging) Log("WebGPU: XMath type not found - ILGPU.Algorithms may not be loaded");
                }
            }
            catch (Exception ex)
            {
                if (VerboseLogging) Log($"WebGPU: Error registering XMath intrinsics: {ex.Message}");
            }

            // Register ILGPU.Algorithms group/warp reduction intrinsics.
            // These override the default IL fallback (PTXWarpExtensions butterfly shuffle)
            // with WGSL subgroup intrinsics (subgroupMax, subgroupMin, subgroupAdd, etc.)
            // The open generic method definition is registered so all TReduction specializations
            // (MaxInt32, MinInt32, AddInt32, etc.) are handled by a single registration.
            try
            {
                var groupExtType = Type.GetType("ILGPU.Algorithms.GroupExtensions, ILGPU.Algorithms");
                var warpExtType = Type.GetType("ILGPU.Algorithms.WarpExtensions, ILGPU.Algorithms");
                const BindingFlags algorithmFlags = BindingFlags.Public | BindingFlags.Static;

                if (groupExtType != null)
                {
                    var groupReduce = groupExtType.GetMethod("Reduce", algorithmFlags);
                    var groupAllReduce = groupExtType.GetMethod("AllReduce", algorithmFlags);

                    if (groupReduce != null)
                    {
                        RegisterIntrinsic(groupReduce, WGSLCodeGenerator.GenerateGroupReduce);
                        if (VerboseLogging) Log("WebGPU: Registered GroupExtensions.Reduce intrinsic");
                    }
                    if (groupAllReduce != null)
                    {
                        RegisterIntrinsic(groupAllReduce, WGSLCodeGenerator.GenerateGroupReduce);
                        if (VerboseLogging) Log("WebGPU: Registered GroupExtensions.AllReduce intrinsic");
                    }
                }
                else
                {
                    if (VerboseLogging) Log("WebGPU: GroupExtensions type not found - ILGPU.Algorithms may not be loaded");
                }

                if (warpExtType != null)
                {
                    var warpReduce = warpExtType.GetMethod("Reduce", algorithmFlags);
                    var warpAllReduce = warpExtType.GetMethod("AllReduce", algorithmFlags);

                    if (warpReduce != null)
                    {
                        RegisterIntrinsic(warpReduce, WGSLCodeGenerator.GenerateWarpReduce);
                        if (VerboseLogging) Log("WebGPU: Registered WarpExtensions.Reduce intrinsic");
                    }
                    if (warpAllReduce != null)
                    {
                        RegisterIntrinsic(warpAllReduce, WGSLCodeGenerator.GenerateWarpReduce);
                        if (VerboseLogging) Log("WebGPU: Registered WarpExtensions.AllReduce intrinsic");
                    }
                }
                else
                {
                    if (VerboseLogging) Log("WebGPU: WarpExtensions type not found - ILGPU.Algorithms may not be loaded");
                }

                // Also register the IL-level implementations that ILGPU inlines when compiling
                // ILGroupExtensions.AllReduce and PTXWarpExtensions.Reduce. Without these, ILGPU
                // compiles the C# IL bodies — which use Warp.IsFirstLane compiled as GroupIndexValue
                // (local_id == 0) instead of LaneIdxValue (subgroup_invocation_id == 0), causing
                // atomicMax to only fire for thread 0 and silently dropping all but the first subgroup.
                const BindingFlags internalFlags = BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Static;

                var ilGroupExtType = Type.GetType("ILGPU.Algorithms.IL.ILGroupExtensions, ILGPU.Algorithms");
                if (ilGroupExtType != null)
                {
                    var ilGroupReduce = ilGroupExtType.GetMethod("Reduce", internalFlags);
                    var ilGroupAllReduce = ilGroupExtType.GetMethod("AllReduce", internalFlags);
                    if (ilGroupReduce != null)
                    {
                        RegisterIntrinsic(ilGroupReduce, WGSLCodeGenerator.GenerateGroupReduce);
                        if (VerboseLogging) Log("WebGPU: Registered ILGroupExtensions.Reduce intrinsic");
                    }
                    if (ilGroupAllReduce != null)
                    {
                        RegisterIntrinsic(ilGroupAllReduce, WGSLCodeGenerator.GenerateGroupReduce);
                        if (VerboseLogging) Log("WebGPU: Registered ILGroupExtensions.AllReduce intrinsic");
                    }
                }

                var ilWarpExtType = Type.GetType("ILGPU.Algorithms.IL.ILWarpExtensions, ILGPU.Algorithms");
                if (ilWarpExtType != null)
                {
                    var ilWarpReduce = ilWarpExtType.GetMethod("Reduce", internalFlags);
                    var ilWarpAllReduce = ilWarpExtType.GetMethod("AllReduce", internalFlags);
                    if (ilWarpReduce != null)
                    {
                        RegisterIntrinsic(ilWarpReduce, WGSLCodeGenerator.GenerateWarpReduce);
                        if (VerboseLogging) Log("WebGPU: Registered ILWarpExtensions.Reduce intrinsic");
                    }
                    if (ilWarpAllReduce != null)
                    {
                        RegisterIntrinsic(ilWarpAllReduce, WGSLCodeGenerator.GenerateWarpReduce);
                        if (VerboseLogging) Log("WebGPU: Registered ILWarpExtensions.AllReduce intrinsic");
                    }
                }

                var ptxWarpExtType = Type.GetType("ILGPU.Algorithms.PTX.PTXWarpExtensions, ILGPU.Algorithms");
                if (ptxWarpExtType != null)
                {
                    var ptxWarpReduce = ptxWarpExtType.GetMethod("Reduce", internalFlags);
                    var ptxWarpAllReduce = ptxWarpExtType.GetMethod("AllReduce", internalFlags);
                    if (ptxWarpReduce != null)
                    {
                        RegisterIntrinsic(ptxWarpReduce, WGSLCodeGenerator.GenerateWarpReduce);
                        if (VerboseLogging) Log("WebGPU: Registered PTXWarpExtensions.Reduce intrinsic");
                    }
                    if (ptxWarpAllReduce != null)
                    {
                        RegisterIntrinsic(ptxWarpAllReduce, WGSLCodeGenerator.GenerateWarpReduce);
                        if (VerboseLogging) Log("WebGPU: Registered PTXWarpExtensions.AllReduce intrinsic");
                    }
                }

            }
            catch (Exception ex)
            {
                if (VerboseLogging) Log($"WebGPU: Error registering group/warp reduction intrinsics: {ex.Message}");
            }

            // Register Half ↔ float conversion intrinsics unconditionally.
            // The default HalfExtensions.ConvertHalfToFloat / ConvertFloatToHalf use
            // static lookup tables that cannot be accessed from GPU code. When inlined,
            // all table reads return zero, producing incorrect results. The generators
            // below handle both modes: native WGSL f32()/f16() when shader-f16 is
            // available, or an f32 pass-through / _f16_to_f32(_f32_to_f16()) round-trip
            // in emulated mode where Half locals are already represented as f32.
            RegisterIntrinsic(
                typeof(HalfExtensions),
                nameof(HalfExtensions.ConvertHalfToFloat),
                WGSLCodeGenerator.GenerateConvertHalfToFloat);
            RegisterIntrinsic(
                typeof(HalfExtensions),
                nameof(HalfExtensions.ConvertFloatToHalf),
                WGSLCodeGenerator.GenerateConvertFloatToHalf);
        }


        /// <summary>
        /// Creates a new entry point.
        /// </summary>
        protected override EntryPoint CreateEntryPoint(
            in EntryPointDescription entry,
            in BackendContext backendContext,
            in KernelSpecialization specialization) =>
            new EntryPoint(
                entry,
                backendContext.SharedMemorySpecification,
                specialization);

        /// <summary>The generators of a kernel and its functions share state (GeneratorArgs): one after the other, as in a browser.</summary>
        protected override bool GenerateFunctionsInParallel => false;

        /// <summary>
        /// Creates the main kernel builder and initializes generator args.
        /// </summary>
        protected override StringBuilder CreateKernelBuilder(
            EntryPoint entryPoint,
            in BackendContext backendContext,
            in KernelSpecialization specialization,
            out WGSLCodeGenerator.GeneratorArgs data)
        {
            var builder = new StringBuilder();

            builder.AppendLine("//");
            builder.Append("// Generated by SpawnDev.ILGPU.WebGPU v");
            builder.AppendLine(Context.Version);
            builder.AppendLine("//");
            builder.AppendLine();

            var typeGenerator = new WGSLTypeGenerator(this, Context.TypeContext);

            // AsAligned16 vec4-load trigger (2026-07-02): when the kernel (or any helper it calls)
            // reads a 16-byte 4×f32 struct element through an AsAligned(>=16) view, bind that view
            // as array<vec4<f32>> so the element load is ONE 128-bit vectorized load on WebGPU
            // (every WGSL load is scalar otherwise - Seven's DAv3 GEMM lever). Opt-in via the
            // AsAligned16() CALL, not the element type, so it never re-lowers an unrelated 4×f32
            // struct (no Rule-1 blast radius). MUST run here - before any generator constructor -
            // so the shared type override is set before the first type access.
            ScanForVec4AlignedViews(backendContext, typeGenerator);

            // For explicitly grouped kernels, use the specialization's MaxNumThreadsPerGroup
            // if available. Do NOT fall back to DefaultMaxWorkgroupSize (the device's max,
            // e.g. 1024) — that would bake a too-large @workgroup_size into the WGSL, causing
            // Group.DimX to return the wrong value and spawning more threads than the dispatch
            // intends. The default path in GetWorkgroupSize() (64 for 1D, etc.) is safe.
            int? maxWorkgroupSize = specialization.MaxNumThreadsPerGroup;
            if (VerboseLogging)
                Log($"[CreateKernelBuilder] spec.MaxNumThreads={specialization.MaxNumThreadsPerGroup}, IsExplicitlyGrouped={entryPoint.IsExplicitlyGrouped}, DefaultMax={DefaultMaxWorkgroupSize}, final={maxWorkgroupSize}");

            data = new WGSLCodeGenerator.GeneratorArgs(
                this,
                typeGenerator,
                entryPoint,
                backendContext.SharedAllocations,
                backendContext.DynamicSharedAllocations,
                maxWorkgroupSize);

            return builder;
        }

        /// <summary>
        /// Scans the kernel method and every helper it calls for <c>AsAligned(&gt;=16)</c> view
        /// loads whose element type is a 16-byte 4×f32 struct, and forces those element types to
        /// WGSL <c>vec4&lt;f32&gt;</c> (one 128-bit vectorized load). See
        /// <see cref="WGSLTypeGenerator.ForceVec4Element"/>. Runs from CreateKernelBuilder BEFORE
        /// any code generator so the shared type generator's override is in place before the first
        /// type access.
        /// </summary>
        private static void ScanForVec4AlignedViews(
            in BackendContext backendContext,
            WGSLTypeGenerator typeGenerator)
        {
            var visited = new HashSet<global::ILGPU.IR.Method>();
            ScanMethodForVec4AlignedViews(backendContext.KernelMethod, typeGenerator, visited);
            foreach (var (method, _) in backendContext)
                ScanMethodForVec4AlignedViews(method, typeGenerator, visited);
        }

        private static void ScanMethodForVec4AlignedViews(
            global::ILGPU.IR.Method method,
            WGSLTypeGenerator typeGenerator,
            HashSet<global::ILGPU.IR.Method> visited)
        {
            if (method == null || !visited.Add(method))
                return;
            foreach (var block in method.Blocks)
            {
                foreach (var entry in block)
                {
                    if (entry.Value is global::ILGPU.IR.Values.Store store)
                    {
                        ScanSharedLaneStore(store, typeGenerator);
                        continue;
                    }
                    if (entry.Value is global::ILGPU.IR.Values.ViewCast viewCast)
                    {
                        ScanVec4SharedViewCast(viewCast, typeGenerator);
                        continue;
                    }
                    if (entry.Value is not global::ILGPU.IR.Values.AsAligned aligned)
                        continue;
                    // View operation only (pointer alignment is not a vectorized array binding),
                    // with a resolvable compile-time alignment of at least 16 bytes (a 4×f32 tile
                    // is exactly a 16-byte vec4).
                    if (!aligned.IsViewOperation)
                        continue;
                    if (!aligned.TryGetAlignmentConstant(out int alignBytes) || alignBytes < 16)
                        continue;
                    if (aligned.Source.Type is not global::ILGPU.IR.Types.AddressSpaceType viewType)
                        continue;
                    if (viewType.ElementType is not global::ILGPU.IR.Types.StructureType elemStruct)
                        continue;
                    if (TryGetFourLaneScalar(elemStruct, typeGenerator, out string scalar))
                        typeGenerator.ForceVec4Element(elemStruct, scalar);
                }
            }
        }

        /// <summary>
        /// A view cast of a SHARED (workgroup) array between a 32-bit scalar and a 16-byte 4-lane struct of that
        /// scalar (<c>SharedMemory.Allocate&lt;float&gt;(n).Cast&lt;F4&gt;()</c>: a tiled GEMM reading its shared
        /// tiles 16 bytes at a time, Tuvok 2026-11-29; or the reverse, a shared F4 array read as floats). The array is
        /// then declared <c>array&lt;vec4&lt;S&gt;, ceil(n/4)&gt;</c> and the struct forced to <c>vec4&lt;S&gt;</c>, so
        /// an F4 element is ONE 16-byte workgroup access (CUDA's ld.shared.v4) and a scalar element is the lane
        /// <c>s[i &gt;&gt; 2][i &amp; 3]</c>, legal WGSL on a workgroup vec4 that the shader compiler addresses as byte
        /// <c>4i</c>. The alternative, a scalar array whose F4 reads assemble four scalar loads, leaves the 16-byte
        /// load to the driver's vectorizer, which needs to prove the 16-byte alignment the declaration states here.
        /// Any other view cast is left to the generator, which rejects it by name (no silent reinterpretation).
        /// </summary>
        /// <summary>
        /// Marks the shared allocation a store writes ONE 32-bit lane of (a scalar store, or a store to a field of a struct
        /// element): WebGPUBackend.ScalarBackedVec4Shared declares such an array as a scalar array when it is also viewed as
        /// 16-byte elements, since lanes of one workgroup vec4 written by different invocations race (WGSL 8.5.1.3). An array
        /// written only as whole 16-byte elements keeps <c>array&lt;vec4&gt;</c> and its single 16-byte accesses.
        /// </summary>
        private static void ScanSharedLaneStore(global::ILGPU.IR.Values.Store store, WGSLTypeGenerator typeGenerator)
        {
            var address = store.Target.Resolve();
            bool lane = store.Value.Type is global::ILGPU.IR.Types.PrimitiveType;
            string kind = lane ? "a scalar store" : "a field store";
            for (int guard = 0; guard < 64 && address != null; guard++)
            {
                switch (address)
                {
                    case global::ILGPU.IR.Values.LoadFieldAddress fieldAddress:
                        lane = true;   // one field of a struct element
                        kind = "a field store";
                        address = fieldAddress.Source.Resolve();
                        continue;
                    case global::ILGPU.IR.Values.LoadElementAddress element:
                        address = element.Source.Resolve();
                        continue;
                    case global::ILGPU.IR.Values.ViewCast cast:
                        address = cast.Value.Resolve();
                        continue;
                    case global::ILGPU.IR.Values.AsAligned aligned:
                        address = aligned.Source.Resolve();
                        continue;
                    case global::ILGPU.IR.Values.AddressSpaceCast spaceCast:
                        address = spaceCast.Value.Resolve();
                        continue;
                    case global::ILGPU.IR.Values.SubViewValue subView:
                        address = subView.Source.Resolve();
                        continue;
                    case global::ILGPU.IR.Values.NewView newView:
                        address = newView.Pointer.Resolve();
                        continue;
                    case global::ILGPU.IR.Values.Alloca alloca when alloca.AddressSpace == global::ILGPU.IR.MemoryAddressSpace.Shared:
                        if (lane)
                            typeGenerator.MarkLaneWrittenSharedAlloca(alloca, $"{kind} in {store.Method.Name}");
                        return;
                    default:
                        // a shared view or pointer of unknown origin (a helper's parameter, a phi): stay on the safe side
                        if (lane && address.Type is global::ILGPU.IR.Types.AddressSpaceType space
                            && space.AddressSpace == global::ILGPU.IR.MemoryAddressSpace.Shared)
                            typeGenerator.MarkUntracedSharedLaneStore($"{kind} in {store.Method.Name} into shared memory of unknown origin ({address.GetType().Name})");
                        return;
                }
            }
        }

        private static void ScanVec4SharedViewCast(
            global::ILGPU.IR.Values.ViewCast viewCast,
            WGSLTypeGenerator typeGenerator)
        {
            if (!TryGetVec4SharedRoot(viewCast, typeGenerator, out var alloca, out string scalar))
                return;
            foreach (var elementType in new[] { viewCast.SourceElementType, viewCast.TargetElementType, alloca.AllocaType })
                if (elementType is global::ILGPU.IR.Types.StructureType structType)
                    typeGenerator.ForceVec4Element(structType, scalar);
            typeGenerator.MarkVec4SharedAlloca(alloca, scalar);
        }

        /// <summary>
        /// True when <paramref name="view"/> is a view of a shared allocation through view casts, sub views,
        /// alignment hints and address space casts only, and every element type on the way (the allocation's
        /// included) is one 32-bit scalar <paramref name="scalar"/> or a 16-byte 4-lane struct of it.
        /// </summary>
        internal static bool TryGetVec4SharedRoot(
            global::ILGPU.IR.Value view,
            WGSLTypeGenerator typeGenerator,
            out global::ILGPU.IR.Values.Alloca alloca,
            out string scalar)
        {
            alloca = null!;
            scalar = "";
            string? lane = null;
            bool sawStruct = false;
            bool Accept(global::ILGPU.IR.Types.TypeNode elementType)
            {
                string elementLane;
                if (elementType is global::ILGPU.IR.Types.StructureType structType)
                {
                    if (!TryGetFourLaneScalar(structType, typeGenerator, out elementLane))
                        return false;
                    sawStruct = true;
                }
                else if (elementType is global::ILGPU.IR.Types.PrimitiveType)
                {
                    elementLane = typeGenerator[elementType];
                    if (elementLane is not ("f32" or "i32" or "u32"))
                        return false;
                }
                else
                    return false;
                lane ??= elementLane;
                return lane == elementLane;
            }
            var current = view.Resolve();
            while (true)
            {
                if (current.Type is global::ILGPU.IR.Types.AddressSpaceType addressType && !Accept(addressType.ElementType))
                    return false;
                switch (current)
                {
                    case global::ILGPU.IR.Values.ViewCast cast:
                        current = cast.Value.Resolve();
                        continue;
                    case global::ILGPU.IR.Values.AsAligned aligned when aligned.IsViewOperation:
                        current = aligned.Source.Resolve();
                        continue;
                    case global::ILGPU.IR.Values.SubViewValue subView:
                        current = subView.Source.Resolve();
                        continue;
                    case global::ILGPU.IR.Values.AddressSpaceCast addressCast:
                        current = addressCast.Value.Resolve();
                        continue;
                    case global::ILGPU.IR.Values.NewView newView
                        when newView.Pointer.Resolve() is global::ILGPU.IR.Values.Alloca
                        {
                            AddressSpace: global::ILGPU.IR.MemoryAddressSpace.Shared
                        } root:
                        if (!Accept(root.AllocaType))
                            return false;
                        // a cast between two scalar types (float <-> int) is no 16-byte access
                        if (!sawStruct)
                            return false;
                        alloca = root;
                        scalar = lane!;
                        return true;
                    default:
                        return false;
                }
            }
        }

        /// <summary>
        /// True if the struct is exactly a 16-byte, 4-lane value of one 32-bit scalar (its flattened
        /// leaf fields are four f32, four i32 or four u32): the WGSL <c>vec4&lt;f32|i32|u32&gt;</c>
        /// layout, <paramref name="scalar"/> its lane type. Classifies fields through the type
        /// generator (matching <c>ComputePackedLayout</c>) so a struct built from nested 2-lane
        /// sub-structs also qualifies. i32 / u32 since 5.4.15-local.3: SpawnDev.ILGPU.ML's Q4_K
        /// GEMV reads its weights as a 4×i32 struct through AsAligned16 (Data 2026-11-02: WebGPU
        /// gained 1% where CUDA gained 3x, the weight loads were four 32-bit loads).
        /// </summary>
        private static bool TryGetFourLaneScalar(
            global::ILGPU.IR.Types.StructureType structType,
            WGSLTypeGenerator typeGenerator,
            out string scalar)
        {
            scalar = "";
            if (structType.NumFields != 4)
                return false;
            string first = typeGenerator[structType.Fields[0]];
            if (first is not ("f32" or "i32" or "u32"))
                return false;
            for (int i = 1; i < structType.NumFields; i++)
                if (typeGenerator[structType.Fields[i]] != first)
                    return false;
            scalar = first;
            return true;
        }

        /// <summary>
        /// Creates a function-code generator for helper methods.
        /// </summary>
        protected override WGSLCodeGenerator CreateFunctionCodeGenerator(
            Method method,
            Allocas allocas,
            WGSLCodeGenerator.GeneratorArgs data)
        {
            // rc.16 work-in-progress: re-activating the rc.14 fn-definition
            // emission path with body-codegen fixes for cross-scope identifier
            // resolution. Methods marked [MethodImpl(NoInlining)] (no IR Inline
            // flag) get emitted as standalone WGSL `fn` definitions; methods
            // with the Inline flag that are still called take views, and the
            // kernel generator writes them (WGSLKernelFunctionGenerator.ViewHelpers.cs).
            // Tracks `Plans/rc16-fn-def-codegen-harden.md`.
            data.FunctionAllocas[method] = allocas;
            if (method.HasFlags(MethodFlags.Inline))
                data.HelperMethods[method] = allocas;
            else
                // Track non-Inline methods so the kernel's IR-scan passes
                // (SetEmulationFlags, ScanForSubgroupAndBroadcastUsage) see
                // 64-bit ops / barriers / broadcasts that live in their bodies.
                // Without this, the kernel emits calls to i64_eq / i64_ge etc.
                // but the emulation library isn't pulled in -> WGSL validator
                // fails with "function called but not defined" (Tuvok's
                // 2026-05-05 fn-definition path bug). rc.16 Bug D follow-up.
                data.NonInlineMethods.Add(method);
            return new WGSLFunctionGenerator(data, method, allocas);
        }

        /// <summary>
        /// Creates a kernel-code generator for the main entry point.
        /// </summary>
        protected override WGSLCodeGenerator CreateKernelCodeGenerator(
            in AllocaKindInformation sharedAllocations,
            Method method,
            Allocas allocas,
            WGSLCodeGenerator.GeneratorArgs data) =>
            new WGSLKernelFunctionGenerator(data, method, allocas);

        /// <summary>
        /// Serializable codegen metadata for a WebGPU kernel - everything BEYOND the WGSL that the
        /// dispatch path needs (scalar packing, binding count, i64 spinlock indices, coalescing,
        /// dynamic-shared overrides), so a cached artifact can rebuild a correct
        /// <see cref="WebGPUCompiledKernel"/> without re-running the transpiler. None of this is
        /// recoverable from the WGSL text, so the precompiled-shader cache MUST carry it.
        /// </summary>
        public sealed record WebGPUKernelMetadata
        {
            /// <summary>Dynamic shared-memory overrides.</summary>
            public IReadOnlyList<DynamicSharedOverrideInfo> DynamicSharedOverrides { get; init; }
                = System.Array.Empty<DynamicSharedOverrideInfo>();
            /// <summary>Scalar-packing manifest (how scalar args pack into _scalar_params).</summary>
            public IReadOnlyList<ScalarPackingEntry> ScalarPackingManifest { get; init; }
                = System.Array.Empty<ScalarPackingEntry>();
            /// <summary>Expected storage-buffer binding count.</summary>
            public int ExpectedBindingCount { get; init; }
            /// <summary>(param, field) indices using i64 spinlock companion buffers.</summary>
            public IReadOnlyList<(int ParamIdx, int FieldIdx)> I64SpinlockParamIndices { get; init; }
                = System.Array.Empty<(int, int)>();
            /// <summary>Coalesce-group manifest.</summary>
            public IReadOnlyList<CoalesceGroupEntry> CoalesceManifest { get; init; }
                = System.Array.Empty<CoalesceGroupEntry>();
            /// <summary>
            /// The kernel's static shared-memory size (the entry point's <see cref="SharedMemorySpecification"/>), or null
            /// when unknown (artifacts written before it was recorded). With it, a cache hit rebuilds the entry point
            /// without the IR and skips IR construction + optimization too, not only the WGSL generation.
            /// </summary>
            public int? SharedMemoryStaticSize { get; init; }
            /// <summary>Whether the kernel uses dynamic shared memory (pairs with <see cref="SharedMemoryStaticSize"/>).</summary>
            public bool SharedMemoryHasDynamic { get; init; }
        }

        /// <summary>
        /// A <see cref="CapabilityProfile"/> describing THIS backend's EFFECTIVE codegen
        /// capabilities - matches <see cref="CapabilityProfiles.FromAccelerator"/> for a device
        /// using this backend, so a warm-registered artifact and a future lookup share a key.
        /// </summary>
        // DEVICE-LEVEL profile only - it MUST mirror CapabilityProfiles.FromAccelerator EXACTLY (the
        // registration-side builder) so a runtime lookup key matches a registered/precompiled key.
        // The per-kernel specialization (workgroup size) is NOT folded in here - it lives in the
        // cache key's separate SpecKey segment (ShaderArtifactCache.SpecKey). Folding it in here was
        // the bug that, when "fixed", collapsed every RadixSort workgroup variant onto one key.
        // internal (not private) so a drift-guard test can assert this == CapabilityProfiles.FromAccelerator.
        internal CapabilityProfile ProfileForThisBackend()
        {
            var features = new HashSet<string>(System.StringComparer.Ordinal);
            if (HasShaderF16) features.Add("shader-f16");
            if (HasSubgroups) features.Add("subgroups");
            if (HasPackedInt8Dot) features.Add(PackedInt8DotLanguageFeature);
            if (GuardF64ErrorTerms) features.Add(F64GuardedFeature);
            if (GuardAppleCompiler) features.Add(AppleGuardFeature);
            CodegenSettingsKey.AddContextSettings(Context, features);
            return new CapabilityProfile
            {
                Backend = AcceleratorType.WebGPU,
                Name = "WebGPU-runtime",
                Float16Native = HasShaderF16,
                Float64Native = false,
                Float64Mode = F64Mode,
                Int64Native = false,
                SubGroups = HasSubgroups,
                WarpSize = HasSubgroups ? DeviceWarpSize : 1,   // FromAccelerator: subGroups ? accelerator.WarpSize : 1
                MaxNumThreadsPerGroup = DefaultMaxWorkgroupSize ?? 0, // device max (== accelerator.MaxNumThreadsPerGroup)
                MaxStorageBufferBindings = 0,
                EnabledFeatures = features,
            };
        }

        /// <summary>
        /// Precompiled-shader cache hook (Layer 3). On a cache HIT, rebuilds the compiled kernel
        /// from the cached WGSL + <see cref="WebGPUKernelMetadata"/> instead of running the
        /// transpiler; on a MISS, runs the normal codegen (<c>base.Compile</c>) and warm-registers
        /// the result so later loads (this session or a precompiled manifest) can hit. The cached
        /// WGSL is the FINAL, validated source (post-placeholder-resolution), so the reconstructed
        /// kernel is byte-identical to the codegen'd one by construction.
        /// </summary>
        /// <summary>
        /// Precompiled-shader cache hook, EARLY form: on a hit whose metadata records the shared-memory specification,
        /// the compiled kernel is rebuilt straight from the cached WGSL + metadata BEFORE ILGPU builds the kernel's IR -
        /// so a hit skips IR construction, the IR transformations and the WGSL generation. MEASURED 2026-10-04 (cold
        /// Anaglyphohol start, Blazor AOT, CPU profile): of ~770 ms spent compiling 119 kernels, the IR part was ~400 ms
        /// and ran even on a late (codegen-only) hit. Any other case falls through to the normal path (and its late hook).
        /// </summary>
        public override CompiledKernel Compile<TBackendHook>(
            in EntryPointDescription entry,
            in KernelSpecialization specialization,
            TBackendHook backendHook)
        {
            var method = entry.MethodSource;
            // NarrowInt64LowWordArithmetic off is a different shader for the same key: that (diagnostic) setting neither
            // reads nor writes the artifact cache
            if (method != null && ShaderArtifactCache.Enabled && NarrowInt64LowWordArithmetic
                && !ShaderArtifactCache.UsesRuntimeValueSpecialization(method)
                && ShaderArtifactCache.TryPeek(method, ProfileForThisBackend(), specialization, ShaderArtifactCache.IsExplicitIndexFirst(entry), out var art)
                && art.Source is { } cachedWgsl
                && art.CodegenMetadata is WebGPUKernelMetadata { SharedMemoryStaticSize: int staticSize } meta)
            {
                var entryPoint = new EntryPoint(
                    entry,
                    new SharedMemorySpecification(staticSize, meta.SharedMemoryHasDynamic),
                    specialization);
                // the normal path rejects this combination after building the IR; a cached kernel passed it then
                if (!(entryPoint.IsImplicitlyGrouped && entryPoint.SharedMemory.HasSharedMemory))
                {
                    ShaderArtifactCache.CountIrSkippedHit();
                    return FromCachedArtifact(entryPoint, cachedWgsl, meta);
                }
            }
            return base.Compile(entry, specialization, backendHook);
        }

        /// <summary>A compiled kernel rebuilt from a cached shader + its dispatch metadata (both cache hooks).</summary>
        private WebGPUCompiledKernel FromCachedArtifact(EntryPoint entryPoint, string cachedWgsl, WebGPUKernelMetadata meta) =>
            new WebGPUCompiledKernel(
                Context,
                entryPoint,
                cachedWgsl,
                meta.DynamicSharedOverrides.Count > 0 ? meta.DynamicSharedOverrides : null,
                meta.ScalarPackingManifest.Count > 0 ? meta.ScalarPackingManifest : null,
                meta.ExpectedBindingCount,
                meta.I64SpinlockParamIndices.Count > 0
                    ? new HashSet<(int, int)>(meta.I64SpinlockParamIndices) : null,
                meta.CoalesceManifest.Count > 0 ? meta.CoalesceManifest : null);

        /// <summary>
        /// Compiles a kernel to WGSL, first checking the shader artifact cache (when enabled and the kernel has no
        /// runtime-value specialization) and registering a newly compiled kernel's WGSL and metadata there.
        /// </summary>
        /// <param name="entryPoint">The kernel entry point.</param>
        /// <param name="backendContext">The backend context.</param>
        /// <param name="specialization">The kernel specialization.</param>
        /// <returns>The compiled kernel.</returns>
        protected override CompiledKernel Compile(
            EntryPoint entryPoint,
            in BackendContext backendContext,
            in KernelSpecialization specialization)
        {
            var method = entryPoint.MethodInfo;
            // Kernels with SpecializedValue<> params bake the runtime value into the IR upstream of
            // this hook (SpecializationCache), so two distinct values are indistinguishable here -
            // there is no complete key. Skip the cache entirely (the per-value compiled-kernel cache
            // one level up already memoizes them, and they are never offline-precompilable).
            bool cacheable = method != null && ShaderArtifactCache.Enabled && NarrowInt64LowWordArithmetic
                && !ShaderArtifactCache.UsesRuntimeValueSpecialization(method);
            if (cacheable)
            {
                var profile = ProfileForThisBackend();
                if (ShaderArtifactCache.TryGet(method!, profile, specialization, ShaderArtifactCache.IsExplicitIndexFirst(entryPoint.Description), out var art)
                    && art.Source is { } cachedWgsl
                    && art.CodegenMetadata is WebGPUKernelMetadata meta)
                {
                    return FromCachedArtifact(entryPoint, cachedWgsl, meta);
                }
            }

            var kernel = base.Compile(entryPoint, backendContext, specialization);

            if (cacheable && kernel is WebGPUCompiledKernel wk)
            {
                var profile = ProfileForThisBackend();
                ShaderArtifactCache.Register(method!, profile, specialization, ShaderArtifactCache.IsExplicitIndexFirst(entryPoint.Description), new ShaderArtifact
                {
                    Backend = AcceleratorType.WebGPU,
                    ProfileCacheKey = profile.ToCacheKeyString(),
                    Source = wk.WGSLSource,
                    SourceMethod = method,   // ExportCache stamps what the shader was generated from
                    EntryPointName = entryPoint.Name,
                    CodegenMetadata = new WebGPUKernelMetadata
                    {
                        DynamicSharedOverrides = wk.DynamicSharedOverrides,
                        ScalarPackingManifest = wk.ScalarPackingManifest,
                        ExpectedBindingCount = wk.ExpectedBindingCount,
                        I64SpinlockParamIndices = new List<(int, int)>(wk.I64SpinlockParamIndices),
                        CoalesceManifest = wk.CoalesceManifest,
                        SharedMemoryStaticSize = entryPoint.SharedMemory.StaticSize,
                        SharedMemoryHasDynamic = entryPoint.SharedMemory.HasDynamicMemory,
                    },
                });
            }
            return kernel;
        }

        // the type f16 (also vec2<f16>; _f16_to_f32 is a name of the emulation library) or a literal with the suffix h (1.5h, 0x1p3h)
        private static readonly System.Text.RegularExpressions.Regex s_f16UsePattern = new(
            @"\bf16\b|(?<![\w.])(?:0[xX][0-9a-fA-F.]+(?:[pP][+-]?\d+)?|\d[\d.]*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)h\b",
            System.Text.RegularExpressions.RegexOptions.CultureInvariant);

        /// <summary>
        /// Creates the final compiled kernel.
        /// </summary>
        protected override CompiledKernel CreateKernel(
            EntryPoint entryPoint,
            CompiledKernel.KernelInfo? kernelInfo,
            StringBuilder builder,
            WGSLCodeGenerator.GeneratorArgs data)
        {
            var wgslSource = builder.ToString();

            // Correctly rounded f32 division / sqrt: only into modules that call them (WGSLEmulationLibrary)
            wgslSource = WGSLEmulationLibrary.ResolveF32CorrectlyRounded(wgslSource, GuardF64ErrorTerms);

            // "enable f16;" only for a module that uses an f16 type or literal (WGSLKernelFunctionGenerator.GenerateHeader).
            const string EnableF16Placeholder = "/*__WGSL_ENABLE_F16_PLACEHOLDER__*/";
            if (wgslSource.Contains(EnableF16Placeholder))
                wgslSource = s_f16UsePattern.IsMatch(wgslSource)
                    ? wgslSource.Replace(EnableF16Placeholder, "enable f16;")
                    : wgslSource.Replace(EnableF16Placeholder + "\r\n", "").Replace(EnableF16Placeholder + "\n", "");

            // Resolve the deferred enable subgroups placeholder.
            // The placeholder was emitted in GenerateHeader() because the IR pre-scan
            // may flag subgroup usage for nodes that are later handled via shared-memory
            // emulation (e.g., 64-bit reductions). Now that the full WGSL is assembled,
            // check if there are actual subgroup builtins in the shader body.
            if (wgslSource.Contains("/*__WGSL_ENABLE_SUBGROUPS_PLACEHOLDER__*/"))
            {
                bool needsSubgroups = s_subgroupUsePattern.IsMatch(wgslSource);
                if (needsSubgroups)
                {
                    // Assert subgroup uniformity. WGSL's uniformity analysis is SYNTACTIC and
                    // conservatively flags subgroup ops (e.g. subgroupShuffleXor in a butterfly
                    // reduce) inside loops whose bound came from a storage buffer (e.g. an
                    // attention seqKV / nLanes), even though that bound is identical for every
                    // invocation in the subgroup -> the control flow IS uniform at runtime. The
                    // module-level diagnostic downgrades the "must only be called from uniform
                    // control flow" error, matching CUDA __shfl semantics (the kernel author is
                    // responsible for uniform usage). Without it the register per-query attention
                    // kernel produced an invalid ComputePipeline on Dawn.
                    wgslSource = wgslSource.Replace(
                        "/*__WGSL_ENABLE_SUBGROUPS_PLACEHOLDER__*/",
                        "enable subgroups;\ndiagnostic(off, subgroup_uniformity);");
                }
                else
                {
                    wgslSource = wgslSource.Replace("/*__WGSL_ENABLE_SUBGROUPS_PLACEHOLDER__*/\r\n", "");
                    wgslSource = wgslSource.Replace("/*__WGSL_ENABLE_SUBGROUPS_PLACEHOLDER__*/\n", "");
                    wgslSource = wgslSource.Replace("/*__WGSL_ENABLE_SUBGROUPS_PLACEHOLDER__*/", "");
                }
            }

            // Resolve the const workgroup_size placeholder.
            // The placeholder was emitted in GenerateModuleHeader() before shared memory
            // allocations were known. Now extract the actual workgroup size from the
            // @compute @workgroup_size(...) annotation and use it for the const declaration.
            if (wgslSource.Contains("/*__WGSL_CONST_WORKGROUP_SIZE_PLACEHOLDER__*/"))
            {
                string wgConst = "const workgroup_size : vec3<u32> = vec3<u32>(64u, 1u, 1u);";
                var wgMatch = s_workgroupSizePattern.Match(wgslSource);
                if (wgMatch.Success)
                {
                    string x = wgMatch.Groups[1].Value;
                    string y = wgMatch.Groups[2].Success ? wgMatch.Groups[2].Value : "1";
                    string z = wgMatch.Groups[3].Success ? wgMatch.Groups[3].Value : "1";
                    wgConst = $"const workgroup_size : vec3<u32> = vec3<u32>({x}u, {y}u, {z}u);";
                }
                wgslSource = wgslSource.Replace("/*__WGSL_CONST_WORKGROUP_SIZE_PLACEHOLDER__*/", wgConst);
            }

            // Resolve the uniform-break flag placeholder: declare the workgroup variable only when a loop break
            // actually broadcasts through it (see WGSLKernelFunctionGenerator.BeginNonUniformBreak).
            const string UniformBreakFlagPlaceholder = "/*__WGSL_UNIFORM_BREAK_FLAG_PLACEHOLDER__*/";
            if (wgslSource.Contains(UniformBreakFlagPlaceholder))
            {
                var flagDecls = new StringBuilder();
                if (wgslSource.Contains("_uf_break_flag")) flagDecls.Append("var<workgroup> _uf_break_flag : u32;");
                // the per-`if` flags of WGSLKernelFunctionGenerator.BeginUniformIf (5.4.47), one per site
                foreach (var name in s_uniformIfFlagPattern.Matches(wgslSource).Select(m => m.Value).Distinct().OrderBy(n => n, StringComparer.Ordinal))
                    flagDecls.Append(flagDecls.Length > 0 ? "\n" : "").Append("var<workgroup> ").Append(name).Append(" : u32;");
                // Group.Broadcast's variable per type, and the exchange arrays of the emulated warp operations and the reductions:
                // one value of 1, 2 or 4 words for every thread of the group (WGSLCodeGenerator.EmitExchange)
                foreach (var name in s_broadcastTempPattern.Matches(wgslSource).Select(m => m.Value).Distinct().OrderBy(n => n, StringComparer.Ordinal))
                    flagDecls.Append(flagDecls.Length > 0 ? "\n" : "").Append("var<workgroup> ").Append(name).Append(" : ").Append(name["_broadcast_temp_".Length..]).Append(';');
                foreach (var words in new[] { 1, 2, 4 })
                    if (wgslSource.Contains($"_exchange{words}["))
                        flagDecls.Append(flagDecls.Length > 0 ? "\n" : "").Append($"var<workgroup> _exchange{words} : array<u32, {WGSLCodeGenerator.GroupThreads} * {words}u>;");
                wgslSource = wgslSource.Replace(UniformBreakFlagPlaceholder, flagDecls.ToString());
                // a kernel that fills the workgroup storage by itself lends the flags one of its elements
                var size = s_workgroupSizePattern.Match(wgslSource);
                long Threads(int part) => size.Groups[part].Success ? long.Parse(size.Groups[part].Value) : 1;
                if (size.Success) wgslSource = WgslBorrowedFlags.Apply(wgslSource, Threads(1) * Threads(2) * Threads(3));
            }

            // Every placeholder of the uniform-if / uniform-break scheme is resolved by now; one left over is a generator bug
            // and invalid WGSL (5.4.47 shipped one, found as a Tint error in a page). Fail here, with the placeholder's name.
            int leftover = wgslSource.IndexOf("/*__UF", StringComparison.Ordinal);
            if (leftover >= 0)
            {
                int leftoverEnd = wgslSource.IndexOf("*/", leftover, StringComparison.Ordinal);
                throw new InvalidOperationException(
                    $"WGSL generation left the placeholder {wgslSource.Substring(leftover, leftoverEnd < 0 ? Math.Min(40, wgslSource.Length - leftover) : leftoverEnd + 2 - leftover)} unresolved");
            }

            // The helpers' loop guard (GuardAppleCompiler, WGSLCodeGenerator.LoopEntryZero): declared and set when one uses it.
            const string LoopZeroInit = "/*__ILGPU_LOOP_ZERO_INIT__*/";
            if (wgslSource.Contains(LoopZeroInit))
            {
                bool used = wgslSource.Contains("_ilgpu_lz");
                wgslSource = wgslSource.Replace(LoopZeroInit, used ? "_ilgpu_lz = group_id.x >> 31u;" : "");
                if (used) wgslSource += "\nvar<private> _ilgpu_lz : u32;\n";
            }

            // Resolve the opaque-zero initializer (WGSLCodeGenerator.FunctionArrayIndex): read the zero slot that the
            // kernel's GenerateHeader reserved, or drop the line when no body indexes a function-scope array dynamically.
            const string OpaqueZeroInit = "/*__ILGPU_OPAQUE_ZERO_INIT__*/";
            if (wgslSource.Contains(OpaqueZeroInit))
                wgslSource = wgslSource.Replace(OpaqueZeroInit,
                    data.OpaqueZero[1] >= 0 ? $"_ilgpu_oz = i32(_scalar_params[{data.OpaqueZero[1]}]);" : "");
            // The f64 library's _f32_opq reads the same zero slot directly (not through _ilgpu_oz: a var<private> is
            // possibly non-uniform to WGSL's uniformity analysis, so a barrier under a branch on an emulated double
            // would stop compiling). SetEmulationFlags requests the slot whenever that library is in the kernel.
            const string OpaqueZeroSlot = "/*__ILGPU_OZ_SLOT__*/";
            if (wgslSource.Contains(OpaqueZeroSlot))
            {
                if (data.OpaqueZero[1] < 0)
                    throw new InvalidOperationException(
                        "WGSL generation: the f64 emulation library reads the opaque zero, but no _scalar_params slot was reserved for it");
                wgslSource = wgslSource.Replace(OpaqueZeroSlot, $"{data.OpaqueZero[1]}u");
            }

            // One line ending (5.4.47): AppendLine writes Environment.NewLine (CRLF on Windows, LF in the browser), and the
            // emulation library's function texts are C# literals that carry the source file's CRLF; trimming only '\n' off
            // them left a lone '\r' before the next line ("}\r\r\n", 46 of them in one TRELLIS kernel). Tint counts a lone CR
            // as a line break, so its warning/error line numbers pointed past the end of the text, and the same kernel gave
            // different text on Windows and in the browser.
            if (wgslSource.Contains('\r')) wgslSource = wgslSource.Replace("\r", "");

            // No trailing `return;` (5.4.47): a void function's body that ends in `return;` right before its closing brace
            // returns there anyway, and after a `loop` that only exits through `return` (a C# `while (true)` with returns
            // inside) Tint warns "code is unreachable" for it - one console line per shader module in every app (TRELLIS.2's
            // DeviceRemesher.Link / UnionImpl, Lore's RX 590, 2026-11-24). Only a void function has a bare `return;`.
            wgslSource = wgslSource.Replace("\n    return;\n}\n", "\n}\n");
            if (wgslSource.EndsWith("\n    return;\n}", StringComparison.Ordinal))
                wgslSource = wgslSource.Substring(0, wgslSource.Length - "    return;\n}".Length) + "}";

            // Deterministic names (5.4.46): the same kernel compiled again must give byte-identical WGSL, because the text keys
            // the compiled-shader cache (and the browser's pipeline cache). See ShaderCanonicalNames. The host-side names are
            // renamed with the same map: dynamic shared-memory overrides, coalesce bindings, struct types in the packing manifest.
            wgslSource = ShaderCanonicalNames.Canonicalize(wgslSource, out var canonicalNames);
            for (int o = 0; o < data.DynamicSharedOverrides.Count; o++)
            {
                var ov = data.DynamicSharedOverrides[o];
                data.DynamicSharedOverrides[o] = new DynamicSharedOverrideInfo(
                    canonicalNames.Rename(ov.ConstantName), canonicalNames.Rename(ov.VariableName), ov.AllocaIndex, ov.ElementSize);
            }
            foreach (var group in data.CoalesceManifest) group.BindingName = canonicalNames.Rename(group.BindingName);
            foreach (var entry in data.ScalarPackingManifest) entry.WgslType = canonicalNames.Rename(entry.WgslType);

            // Prepend kernel method name as a comment for identification
            var methodName = entryPoint.MethodInfo?.Name ?? "unknown";
            wgslSource = $"// Kernel: {methodName}\n" + wgslSource;

            // Run structural validation before caching
            ValidateWGSL(wgslSource, methodName);

            LastGeneratedWGSL = wgslSource;
            AllGeneratedWGSL.Add(wgslSource);

            // Populate named WGSL registry with structural metadata
            int regWorkgroupSize = 0;
            var regWgMatch = s_workgroupSizeSimplePattern.Match(wgslSource);
            if (regWgMatch.Success)
                regWorkgroupSize = int.Parse(regWgMatch.Groups[1].Value);
            int regBindingCount = data.ExpectedBindingCountHolder.Count > 0
                ? data.ExpectedBindingCountHolder[0] : 0;
            int regSharedBytes = 0;
            var sharedVarNames = new List<string>();
            foreach (var m in s_sharedMemoryPattern.Matches(wgslSource)
                .Cast<System.Text.RegularExpressions.Match>())
            {
                regSharedBytes += int.Parse(m.Groups[1].Value) * 4; // each element is 4 bytes
            }
            foreach (var m in s_sharedVarDeclPattern.Matches(wgslSource)
                .Cast<System.Text.RegularExpressions.Match>())
            {
                sharedVarNames.Add(m.Groups[1].Value);
            }
            // Count emulation functions defined in this shader
            int emuFnCount = 0;
            foreach (var m in s_fnNamePattern.Matches(wgslSource)
                .Cast<System.Text.RegularExpressions.Match>())
            {
                var fn = m.Groups[1].Value;
                if (fn.StartsWith("i64_") || fn.StartsWith("u64_") || fn.StartsWith("f64_"))
                    emuFnCount++;
            }
            WGSLRegistry[methodName] = new WGSLEntry(
                KernelName: methodName,
                Source: wgslSource,
                WorkgroupSize: regWorkgroupSize,
                SharedMemoryBytes: regSharedBytes,
                BindingCount: regBindingCount,
                LineCount: wgslSource.Split('\n').Length,
                EmulationFunctionCount: emuFnCount,
                SharedMemoryVars: sharedVarNames.ToArray(),
                UsesBarriers: wgslSource.Contains("workgroupBarrier()") || wgslSource.Contains("storageBarrier()"),
                UsesAtomics: wgslSource.Contains("atomicAdd(") || wgslSource.Contains("atomicMax(") ||
                    wgslSource.Contains("atomicMin(") || wgslSource.Contains("atomicStore(") ||
                    wgslSource.Contains("atomicLoad(") || wgslSource.Contains("atomicCompareExchangeWeak(") ||
                    wgslSource.Contains("atomicAnd(") || wgslSource.Contains("atomicOr(") ||
                    wgslSource.Contains("atomicXor(") || wgslSource.Contains("atomicExchange("),
                UsesSubgroups: wgslSource.Contains("enable subgroups;"),
                UniformityTransformApplied: wgslSource.Contains("_uf_group_iter") || wgslSource.Contains("_uf_tile_iter"),
                UsesI64Emulation: wgslSource.Contains("emu_i64"),
                UsesF64Emulation: wgslSource.Contains("emu_f64"),
                Timestamp: DateTime.UtcNow);

            // Auto-dump WGSL to file if configured (desktop only)
            if (WGSLDumpPath != null && !OperatingSystem.IsBrowser())
            {
                try
                {
                    Directory.CreateDirectory(WGSLDumpPath);
                    File.WriteAllText(Path.Combine(WGSLDumpPath, $"{methodName}.wgsl"), wgslSource);
                }
                catch { /* best-effort dump */ }
            }

            // Fire callback for browser shader debug (ShaderDebugService)
            try { OnShaderCompiled?.Invoke(methodName, wgslSource, WGSLRegistry[methodName]); }
            catch (Exception ex) { if (VerboseLogging) Log($"[WebGPU] OnShaderCompiled subscriber error: {ex.Message}"); }

            if (VerboseLogging)
            {
                Log($"--- GENERATED WGSL ({methodName}) ---");
                Log(wgslSource);
                Log("-----------------------");
            }

            return new WebGPUCompiledKernel(
                Context,
                entryPoint,
                wgslSource,
                data.DynamicSharedOverrides.Count > 0 ? data.DynamicSharedOverrides : null,
                data.ScalarPackingManifest.Count > 0 ? data.ScalarPackingManifest : null,
                data.ExpectedBindingCountHolder.Count > 0 ? data.ExpectedBindingCountHolder[0] : 0,
                data.I64SpinlockParamIndices.Count > 0 ? data.I64SpinlockParamIndices : null,
                data.CoalesceManifest.Count > 0 ? data.CoalesceManifest : null);
        }

        #endregion
    }

    /// <summary>
    /// Represents a compiled WebGPU/WGSL kernel.
    /// </summary>
    public class WebGPUCompiledKernel : CompiledKernel
    {
        /// <summary>
        /// Gets the generated WGSL source code.
        /// </summary>
        public string WGSLSource { get; }

        private string? _methodName;
        /// <summary>The kernel method's name, kept: reflection hands out a new string at every call in the browser's runtime.</summary>
        internal string MethodName => _methodName ??= EntryPoint?.MethodInfo?.Name ?? "unknown";

        private (int X, int Y, int Z)? _compiledWorkgroupSize;

        private static readonly System.Text.RegularExpressions.Regex s_compiledWorkgroupSizePattern =
            new(@"@workgroup_size\((\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?\)",
                System.Text.RegularExpressions.RegexOptions.Compiled);

        /// <summary>
        /// The <c>@workgroup_size</c> baked into <see cref="WGSLSource"/> at compile time, parsed ONCE
        /// and memoized. The dispatch path uses this instead of re-running a full-WGSL regex on every
        /// dispatch (the workgroup-patch compare and the dispatch-log record) — the size is constant for
        /// a compiled kernel. Returns (0,0,0) if no <c>@workgroup_size</c> is present in the WGSL.
        /// </summary>
        public (int X, int Y, int Z) CompiledWorkgroupSize =>
            _compiledWorkgroupSize ??= ParseCompiledWorkgroupSize(WGSLSource);

        private long? _functionArrayBytes;
        /// <summary>
        /// Bytes of <c>function</c> / <c>private</c> address-space arrays the kernel's WGSL declares per invocation (an
        /// upper bound; see <see cref="WgslFunctionArrays"/>). Measured once from <see cref="WGSLSource"/>, so it also
        /// holds for kernels rebuilt from the shader artifact cache. Drives the NVIDIA large-function-array workaround
        /// (<see cref="WebGPUBackend.NvidiaLargeFunctionArrayFlush"/>, https://github.com/LostBeard/SpawnDev.ILGPU/issues/10).
        /// </summary>
        public long FunctionArrayBytes =>
            _functionArrayBytes ??= WgslFunctionArrays.EstimateBytes(WGSLSource);

        internal static (int X, int Y, int Z) ParseCompiledWorkgroupSize(string wgsl)
        {
            var m = s_compiledWorkgroupSizePattern.Match(wgsl);
            if (!m.Success) return (0, 0, 0);
            int x = int.Parse(m.Groups[1].Value);
            int y = m.Groups[2].Success ? int.Parse(m.Groups[2].Value) : 1;
            int z = m.Groups[3].Success ? int.Parse(m.Groups[3].Value) : 1;
            return (x, y, z);
        }

        /// <summary>
        /// Gets the dynamic shared memory override constant metadata.
        /// Empty list if no dynamic shared memory is used.
        /// </summary>
        public IReadOnlyList<DynamicSharedOverrideInfo> DynamicSharedOverrides { get; }

        /// <summary>
        /// Returns true if this kernel uses dynamic shared memory.
        /// </summary>
        public bool HasDynamicSharedMemory => DynamicSharedOverrides.Count > 0;

        /// <summary>
        /// Gets the scalar packing manifest describing how scalar params are packed into a single buffer.
        /// Empty list if no scalar packing is used (e.g., no scalar params).
        /// </summary>
        public IReadOnlyList<ScalarPackingEntry> ScalarPackingManifest { get; }

        /// <summary>
        /// Returns true if this kernel uses scalar parameter packing.
        /// </summary>
        public bool HasScalarPacking => ScalarPackingManifest.Count > 0;

        private int _packedScalarByteLength = -1;
        /// <summary>
        /// Bytes of this kernel's packed scalar buffer: the scalar slots (min 4), grown to cover every view-offset,
        /// view-count and coalesce-offset word - in manifest order, exactly as the per-dispatch packer used to grow
        /// its array entry by entry. Fixed per kernel, so computed once.
        /// </summary>
        public int PackedScalarByteLength
        {
            get
            {
                if (_packedScalarByteLength >= 0) return _packedScalarByteLength;
                int totalSlots = 0;
                foreach (var e in ScalarPackingManifest) totalSlots = Math.Max(totalSlots, e.ByteOffset / 4 + e.SlotCount);
                int len = Math.Max(totalSlots * 4, 4);
                foreach (var e in ScalarPackingManifest)
                    if (!e.IsUserDim && (e.IsCoalesceFieldOffset || e.IsViewOffset || e.IsViewCount) && e.ByteOffset + 4 > len)
                        len = e.ByteOffset + 4;
                return _packedScalarByteLength = len;
            }
        }

        private ScalarPackingEntry[]? _scalarPackingEntries;
        /// <summary><see cref="ScalarPackingManifest"/> as an array: a launch walks it without an enumerator object.</summary>
        internal ScalarPackingEntry[] ScalarPackingEntries => _scalarPackingEntries ??= ScalarPackingManifest.ToArray();

        private int _scalarSlotByteLength = -1;
        /// <summary>Bytes of the scalar slots alone (min 4), without the view-offset words <see cref="PackedScalarByteLength"/> adds.</summary>
        internal int ScalarSlotByteLength
        {
            get
            {
                if (_scalarSlotByteLength >= 0) return _scalarSlotByteLength;
                int totalSlots = 0;
                foreach (var e in ScalarPackingManifest) totalSlots = Math.Max(totalSlots, e.ByteOffset / 4 + e.SlotCount);
                return _scalarSlotByteLength = Math.Max(totalSlots * 4, 4);
            }
        }

        /// <summary>The argument layout of this kernel's launches without struct arguments; null before the first one.</summary>
        internal WebGPUArgumentLayout? ArgumentLayout { get; set; }

        private int[]? _viewElementWords;
        /// <summary><see cref="ScalarPackingEntry.ViewElementWords"/> of the view at a binding; 1 for a binding without an offset slot.</summary>
        internal int ViewElementWordsAt(int bindingIndex)
        {
            var words = _viewElementWords;
            if (words == null)
            {
                int count = 0;
                foreach (var e in ScalarPackingManifest) if (e.IsViewOffset) count = Math.Max(count, e.ViewBindingIndex + 1);
                words = new int[count];
                Array.Fill(words, 1);
                foreach (var e in ScalarPackingManifest) if (e.IsViewOffset && e.ViewBindingIndex >= 0) words[e.ViewBindingIndex] = Math.Max(1, e.ViewElementWords);
                _viewElementWords = words;
            }
            return bindingIndex < words.Length ? words[bindingIndex] : 1;
        }

        /// <summary>
        /// The number of @group(0) bindings emitted in the WGSL. Used to validate
        /// that the bind group entry count matches the shader layout.
        /// </summary>
        public int ExpectedBindingCount { get; }

        /// <summary>
        /// Spinlock-companion-buffer keys for i64/f64 Min/Max/Exchange atomics.
        /// Key: (ParamIdx, FieldIdx). FieldIdx=-1 for direct view params;
        /// FieldIdx>=0 for body-struct view fields. The dispatch code auto-allocates one
        /// lock buffer per entry and binds it (in OrderBy order, matching WGSL emission).
        /// </summary>
        public IReadOnlySet<(int ParamIdx, int FieldIdx)> I64SpinlockParamIndices { get; }

        /// <summary>
        /// Returns true if this kernel needs spinlock buffers for i64 atomics.
        /// </summary>
        public bool HasI64Spinlocks => I64SpinlockParamIndices.Count > 0;

        /// <summary>
        /// Manifest of body-struct ArrayView fields that share coalesced storage-buffer
        /// bindings. Empty when the kernel fits within the device's binding limit
        /// without coalescing. Each entry says "fields F1, F2, ... of body-struct
        /// param N share binding @binding(K)"; the dispatcher allocates one GPU buffer
        /// per entry, concatenates each member's data, and binds it once.
        /// </summary>
        public IReadOnlyList<CoalesceGroupEntry> CoalesceManifest { get; }

        /// <summary>Returns true if any coalesce group is active for this kernel.</summary>
        public bool HasCoalesceGroups => CoalesceManifest.Count > 0;

        /// <summary>
        /// Creates a new compiled WebGPU kernel.
        /// </summary>
        public WebGPUCompiledKernel(
            Context context,
            EntryPoint entryPoint,
            string wgslSource,
            IReadOnlyList<DynamicSharedOverrideInfo>? dynamicSharedOverrides = null,
            IReadOnlyList<ScalarPackingEntry>? scalarPackingManifest = null,
            int expectedBindingCount = 0,
            IReadOnlySet<(int ParamIdx, int FieldIdx)>? i64SpinlockParamIndices = null,
            IReadOnlyList<CoalesceGroupEntry>? coalesceManifest = null)
            : base(context, entryPoint, null)
        {
            WGSLSource = wgslSource;
            DynamicSharedOverrides = dynamicSharedOverrides ?? Array.Empty<DynamicSharedOverrideInfo>();
            ScalarPackingManifest = scalarPackingManifest ?? Array.Empty<ScalarPackingEntry>();
            ExpectedBindingCount = expectedBindingCount;
            I64SpinlockParamIndices = i64SpinlockParamIndices ?? new HashSet<(int, int)>();
            CoalesceManifest = coalesceManifest ?? Array.Empty<CoalesceGroupEntry>();
        }
    }

    /// <summary>
    /// How the arguments of a kernel WITHOUT struct arguments map to its bindings and scalar slots. It follows from the compiled
    /// kernel and the argument types alone, so a launch reuses the one the first launch worked out. (A struct argument is
    /// flattened into its fields at every launch, which reads the values: those kernels have no layout object.)
    /// </summary>
    internal sealed class WebGPUArgumentLayout
    {
        private readonly Type?[] _types;
        /// <summary>Index of each argument in the expanded argument list (the same index: nothing is expanded).</summary>
        internal readonly int[] ArgsToEffectiveOffset;
        /// <summary>Scalar slot per argument index. Never changed: launches read it concurrently.</summary>
        internal readonly Dictionary<int, ScalarPackingEntry> PackedScalars;
        /// <summary>True for the arguments in <see cref="PackedScalars"/>.</summary>
        internal readonly bool[] IsPackedScalar;
        /// <summary>The base-view delegate of each 1D view argument; null for the others.</summary>
        internal readonly Func<object, IContiguousArrayView>?[] OneDAccessors;
        /// <summary>Bits per element of each 1D view argument, filled at its first use (0 = not yet).</summary>
        internal readonly int[] BitsPerElement;
        /// <summary>Writes a launch's batch record straight from its arguments; null when these launches need the general path.</summary>
        internal WebGPUDirectLaunch? Direct;

        internal WebGPUArgumentLayout(object[] args, Dictionary<int, ScalarPackingEntry> packedScalars, int[] argsToEffectiveOffset,
            Func<object, IContiguousArrayView>?[] oneDAccessors)
        {
            _types = new Type?[args.Length];
            IsPackedScalar = new bool[args.Length];
            BitsPerElement = new int[args.Length];
            PackedScalars = new Dictionary<int, ScalarPackingEntry>(packedScalars);   // the caller reuses its dictionary
            ArgsToEffectiveOffset = argsToEffectiveOffset;
            OneDAccessors = oneDAccessors;
            for (int i = 0; i < args.Length; i++)
            {
                _types[i] = args[i]?.GetType();
                IsPackedScalar[i] = PackedScalars.ContainsKey(i);
            }
        }

        /// <summary>True when the arguments have exactly the types this layout was worked out for.</summary>
        internal bool Matches(object[] args)
        {
            var types = _types;
            if (args.Length != types.Length) return false;
            for (int i = 0; i < types.Length; i++)
                if (!ReferenceEquals(args[i]?.GetType(), types[i])) return false;
            return true;
        }

        /// <summary>Test check (<see cref="WebGPUBackend.VerifyScalarPacking"/>): the kept layout equals a newly worked out one.</summary>
        internal void ThrowIfDifferent(Dictionary<int, ScalarPackingEntry> packedScalars, int[] argsToEffectiveOffset, string kernelName)
        {
            bool same = packedScalars.Count == PackedScalars.Count && argsToEffectiveOffset.AsSpan().SequenceEqual(ArgsToEffectiveOffset);
            foreach (var kv in packedScalars)
                same &= PackedScalars.TryGetValue(kv.Key, out var e) && Equals(e, kv.Value);
            if (!same)
                throw new InvalidOperationException($"[WebGPU] the kept argument layout of kernel '{kernelName}' differs from a new one.");
        }
    }

    /// <summary>
    /// Argument mapper for WebGPU kernel parameters.
    /// </summary>
    public class WebGPUArgumentMapper : ArgumentMapper
    {
        /// <summary>
        /// Creates a new WebGPU argument mapper.
        /// </summary>
        public WebGPUArgumentMapper(Context context) : base(context) { }

        /// <summary>
        /// Maps a view type to its WebGPU equivalent.
        /// </summary>
        protected override System.Type MapViewType(System.Type viewType, System.Type elementType)
        {
            return viewType;
        }

        /// <summary>
        /// Maps a view instance for kernel invocation.
        /// </summary>
        protected override void MapViewInstance<TILEmitter, TSource, TTarget>(
            in TILEmitter emitter,
            System.Type viewType,
            in TSource source,
            in TTarget target)
        {
            // View mapping is handled separately for WebGPU
        }
    }

    /// <summary>
    /// Capability context for WebGPU backend.
    /// </summary>
    public class WebGPUCapabilityContext : CapabilityContext
    {
        /// <summary>
        /// Creates a new WebGPU capability context.
        /// </summary>
        public WebGPUCapabilityContext() : base()
        {
        }
    }

    /// <summary>
    /// Describes a coalesced storage-buffer binding shared by multiple body-struct
    /// ArrayView fields of the same element type. Produced by
    /// <c>WGSLKernelFunctionGenerator.DecideCoalesceGroups</c> when a kernel would
    /// otherwise exceed <c>maxStorageBuffersPerShaderStage</c>; consumed by
    /// <c>WebGPUAccelerator</c> at dispatch time to allocate one shared GPU buffer
    /// per group, copy each member's data into it, and bind ONCE instead of N times.
    /// </summary>
    public class CoalesceGroupEntry
    {
        /// <summary>
        /// IR parameter index of the body-struct holding the coalesced fields when
        /// <see cref="IsDirectParam"/> is false. -1 (unused) when <see cref="IsDirectParam"/> is true.
        /// </summary>
        public int BodyStructParamIndex { get; set; }

        /// <summary>
        /// True when this group coalesces same-typed direct ArrayView kernel parameters
        /// (rather than body-struct view fields). When true, <see cref="MemberDirectParamIndices"/>
        /// holds the IR parameter indices of the grouped direct params and
        /// <see cref="BodyStructParamIndex"/> / <see cref="MemberFieldIndices"/> are unused.
        /// (rc.16 direct-param coalesce, 2026-05-05.)
        /// </summary>
        public bool IsDirectParam { get; set; } = false;

        /// <summary>
        /// True when this is a SUB-WORD direct-param coalesce group (Int8/UInt8/Int16/
        /// UInt16/Float16). The shared binding storage class is `array&lt;atomic&lt;u32&gt;&gt;`
        /// (matches existing sub-word direct param storage); per-member offsets stored in
        /// `_scalar_params` are ELEMENT counts (byte_offset / SubWordElementByteSize), not
        /// u32-slot offsets. Used by the dispatcher to choose the right offset formula.
        /// (rc.16 direct-param coalesce v2 sub-word, 2026-05-05.)
        /// </summary>
        public bool IsSubWord { get; set; } = false;

        /// <summary>
        /// Element byte size for sub-word groups (1 for Int8/UInt8; 2 for Int16/UInt16/Float16).
        /// 0 when <see cref="IsSubWord"/> is false.
        /// </summary>
        public int SubWordElementByteSize { get; set; } = 0;

        /// <summary>
        /// Element-type key identifying which fields share this binding.
        /// One of: "i32", "u32", "f32", "u32_emu_i64", "u32_emu_f64".
        /// </summary>
        public string ElementTypeKey { get; set; } = "";

        /// <summary>The WGSL identifier for the shared binding, e.g. "param1_i32_coalesced".</summary>
        public string BindingName { get; set; } = "";

        /// <summary>The @binding(N) slot occupied by this group's coalesced buffer.</summary>
        public int BindingIndex { get; set; } = -1;

        /// <summary>WGSL element type of the binding (i32/u32/f32 — emu_64 always rides as u32).</summary>
        public string BindingWgslType { get; set; } = "u32";

        /// <summary>1 for i32/f32/u32; 2 for emu_i64/emu_f64 (each logical element occupies 2 u32 slots).</summary>
        public int ElementWordsPerSlot { get; set; } = 1;

        /// <summary>
        /// Body-struct field indices that participate in this group, in concatenation order.
        /// The runtime appends each field's GPU buffer data into the shared buffer in this order.
        /// Used when <see cref="IsDirectParam"/> is false.
        /// </summary>
        public List<int> MemberFieldIndices { get; set; } = new();

        /// <summary>
        /// Direct ArrayView parameter indices (in IR Method.Parameters space) participating in this
        /// group, in concatenation order. Used when <see cref="IsDirectParam"/> is true.
        /// (rc.16 direct-param coalesce, 2026-05-05.)
        /// </summary>
        public List<int> MemberDirectParamIndices { get; set; } = new();
    }

    /// <summary>
    /// Describes how a single scalar kernel parameter is packed into the shared scalar buffer.
    /// </summary>
    public class ScalarPackingEntry
    {
        /// <summary>The kernel parameter index (matches ILGPU EntryPoint.Parameters).</summary>
        public int ParamIndex { get; set; }

        /// <summary>Byte offset within the packed buffer where this scalar starts.</summary>
        public int ByteOffset { get; set; }

        /// <summary>Size in bytes of this scalar (4 for i32/f32/u32, 8 for emulated f64/i64).</summary>
        public int ByteSize { get; set; }

        /// <summary>The WGSL type string for unpacking (e.g., "i32", "f32", "u32").</summary>
        public string WgslType { get; set; } = "i32";

        /// <summary>True if this is an emulated 64-bit float parameter.</summary>
        public bool IsEmulatedF64 { get; set; }

        /// <summary>True if this is an emulated 64-bit integer parameter.</summary>
        public bool IsEmulatedI64 { get; set; }

        /// <summary>True if this is a struct parameter.</summary>
        public bool IsStruct { get; set; }

        /// <summary>
        /// True if this entry represents the element offset of a buffer view binding.
        /// When true, the runtime packs contiguous.Index (element count) at this slot
        /// so the WGSL shader can offset array accesses for sub-views.
        /// </summary>
        public bool IsViewOffset { get; set; }

        /// <summary>
        /// For IsViewOffset entries: the binding index of the associated buffer.
        /// This lets the runtime correlate the packed scalar slot with the correct buffer binding.
        /// </summary>
        public int ViewBindingIndex { get; set; } = -1;

        /// <summary>
        /// For IsViewOffset entries: the u32 words of one element of the WGSL array when the shader indexes whole elements wider than a
        /// word (<c>array&lt;vec4&lt;f32&gt;&gt;</c>, <c>array&lt;struct&gt;</c>); the runtime then packs the offset in such elements. 1: the offset is
        /// in u32 words (or in elements, for elements that are not whole words).
        /// </summary>
        public int ViewElementWords { get; set; } = 1;

        /// <summary>
        /// True if this entry represents the element COUNT of a packed-struct body-struct view.
        /// The runtime packs the actual element count (contiguous.Length) here so the WGSL
        /// length field reads the true count instead of trying to derive it from arrayLength().
        /// </summary>
        public bool IsViewCount { get; set; }

        /// <summary>
        /// For IsViewCount entries: the binding index of the associated buffer.
        /// </summary>
        public int ViewCountBindingIndex { get; set; } = -1;

        /// <summary>
        /// True if this entry represents the element offset of a body-struct view field that
        /// participates in a coalesced storage-buffer binding. Unlike IsViewOffset, the value
        /// is NOT a sub-view's element offset of its parent buffer — it is the field's offset
        /// within the SHARED coalesced buffer, computed by the runtime from the running sum
        /// of preceding member field lengths in the same group.
        /// </summary>
        public bool IsCoalesceFieldOffset { get; set; }

        /// <summary>For IsCoalesceFieldOffset entries: the body-struct param index (IR param index).</summary>
        public int CoalesceBodyStructParamIndex { get; set; } = -1;

        /// <summary>For IsCoalesceFieldOffset entries: the body-struct field index within the struct.</summary>
        public int CoalesceFieldIndex { get; set; } = -1;

        /// <summary>Number of u32 slots this scalar occupies (1 for 4-byte, 2 for 8-byte).</summary>
        public int SlotCount => (ByteSize + 3) / 4;

        /// <summary>
        /// True for the auto-grouped kernel's user dimension (always slot 0): the runtime packs the dispatch's
        /// logical thread count here and the WGSL range check reads it as <c>_ilgpu_user_dim</c>. It used to be a
        /// pipeline <c>override</c> constant, which made every distinct dispatch size a NEW compute pipeline (a
        /// full Tint/DXC compile - MEASURED 2026-09-27 ~400 ms per batch for SpawnScene's GPU RANSAC, whose batch
        /// sizes all differ).
        /// </summary>
        public bool IsUserDim { get; set; }

        /// <summary>For IsUserDim and IsExplicitIndex entries: which component this slot holds (0 = X, 1 = Y, 2 = Z;
        /// 3 = the Grid.DimX of an explicitly grouped launch, an IsUserDim entry).</summary>
        public int UserDimAxis { get; set; }

        /// <summary>
        /// True for a component (<see cref="UserDimAxis"/>) of an explicitly grouped kernel's Index1D / Index2D / Index3D
        /// first parameter: an ordinary argument, packed from the launch's first argument (the slots right after any user
        /// dimension; <see cref="ParamIndex"/> is -4). The generator bound that parameter to the thread's global index
        /// until 2026-12-01 (a kernel comparing its thread with a passed extent compared it with itself).
        /// </summary>
        public bool IsExplicitIndex { get; set; }

        /// <summary>
        /// A slot that is always 0 (the packers leave it as allocated; <see cref="ParamIndex"/> is -3, so no argument
        /// maps to it). The shader reads it into <c>_ilgpu_oz</c> and adds it to every non-constant index into a
        /// function-scope array: a zero the shader compiler cannot see through, for the NVIDIA D3D12 driver bug
        /// described at <see cref="WGSLCodeGenerator.FunctionArrayIndex"/>.
        /// </summary>
        public bool IsZeroSlot { get; set; }
    }
}
