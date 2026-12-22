using System.Diagnostics.CodeAnalysis;
// ---------------------------------------------------------------------------------------
//                               SpawnDev.ILGPU.Wasm
//                    WebAssembly Compute Backend for Blazor WebAssembly
//
// File: WasmAccelerator.cs
//
// Accelerator implementation that dispatches compiled Wasm kernels to Web Workers.
// Each worker instantiates the Wasm module with shared memory and runs the kernel.
// ---------------------------------------------------------------------------------------

using global::ILGPU;
using global::ILGPU.Backends;
using global::ILGPU.Runtime;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.ILGPU.Wasm.Backend;
using System.Collections.Concurrent;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;

namespace SpawnDev.ILGPU.Wasm
{
    /// <summary>
    /// Wasm accelerator implementation for ILGPU.
    /// Compiles kernels to WebAssembly binary and executes them on the main thread (Phase 1).
    /// </summary>
    public class WasmAccelerator : KernelAccelerator<WasmCompiledKernel, WasmKernel>
    {
        // OOB diagnostic: last dispatch's view layout (for error messages)
        private ViewLayoutDiag? _lastViewLayoutDiag;

        /// <summary>A dispatch's view layout, formatted on demand for an error message.</summary>
        private sealed class ViewLayoutDiag
        {
            private readonly List<(bool isBuffer, WasmMemoryBuffer? buffer, int length, int stride, int stride2, object? value, int[]? extents)> _args;
            private readonly List<int> _viewBufferIdx, _bufferOffsets, _viewSubOffsets, _viewElemSizes;
            private readonly List<(int minByte, int maxByte)> _bufferRanges;
            private readonly int _memorySize;

            public ViewLayoutDiag(
                List<(bool isBuffer, WasmMemoryBuffer? buffer, int length, int stride, int stride2, object? value, int[]? extents)> args,
                List<int> viewBufferIdx, List<(int minByte, int maxByte)> bufferRanges, List<int> bufferOffsets,
                List<int> viewSubOffsets, List<int> viewElemSizes, int memorySize)
            {
                _args = args; _viewBufferIdx = viewBufferIdx; _bufferRanges = bufferRanges; _bufferOffsets = bufferOffsets;
                _viewSubOffsets = viewSubOffsets; _viewElemSizes = viewElemSizes; _memorySize = memorySize;
            }

            public override string ToString()
            {
                var diagSb = new System.Text.StringBuilder();
                int viewCheckIdx = 0;
                foreach (var (isB, _, lenCheck, _, _, _, _) in _args)
                {
                    if (!isB) continue;
                    int bIdx = _viewBufferIdx[viewCheckIdx];
                    var (diagRMin, _) = _bufferRanges[bIdx];
                    if (diagRMin == int.MaxValue) diagRMin = 0;
                    int vOff = _bufferOffsets[bIdx] + _viewSubOffsets[viewCheckIdx] - diagRMin;
                    int dataEnd = vOff + lenCheck * _viewElemSizes[viewCheckIdx];
                    diagSb.Append($" V{viewCheckIdx}:[{vOff}..{dataEnd})/{_memorySize}");
                    viewCheckIdx++;
                }
                return diagSb.ToString();
            }
        }

        // Pending async work (kernel dispatches)
        internal readonly List<Task> _pendingWork = new();
        /// <summary>
        /// Diagnostic: implicit-index argument handling of the latest dispatch (full detail for the
        /// first 4 dispatches, only the dispatch number after that). Read by tests.
        /// </summary>
        public static string? _lastImplicitIndexDebug;
        /// <summary>
        /// Diagnostic: struct-argument serialization of the latest dispatch (scratch offset and view
        /// pointers per struct argument), or null when it had none. Read by tests.
        /// </summary>
        public static string? _lastStructSerialDebug;

        // Worker count for parallel dispatch
        private int _workerCount = 4;

        /// <summary>
        /// Per-dispatch watchdog timeout in seconds. If the worker tasks for a single
        /// dispatch don't all complete within this window, throw a <see cref="TimeoutException"/>
        /// with diagnostic context (kernel name, dispatch number, completion ratio).
        ///
        /// Default 120s — large enough that legitimately-slow Wasm kernels (large Conv2D
        /// on big tensors) complete in time, small enough that an infinite-loop kernel
        /// surfaces in 2 minutes instead of hitting the outer harness 10-minute timeout.
        /// Set to 0 to disable. Surfaced 2026-05-04 by Data's StyleMosaic Wasm hang
        /// where the kernel didn't error but never posted back.
        /// </summary>
        public static int WasmDispatchWatchdogSeconds { get; set; } = 120;

        /// <summary>
        /// Maximum SharedArrayBuffer-backed WebAssembly.Memory size in 64 KiB pages.
        /// Set at construction from <see cref="WasmBackendOptions.MaxLinearMemoryPages"/>
        /// (default 16384 / 1 GiB). Used as the <c>maximum</c> argument when the accelerator
        /// allocates the cached <c>WebAssembly.Memory</c> on first dispatch — once the cached
        /// memory exists, <c>memory.grow</c> can extend its <c>initial</c> up to this value
        /// but cannot raise the <c>maximum</c>. Override before the first dispatch.
        /// </summary>
        private int _maxLinearMemoryPages = 16384;

        /// <summary>
        /// Number of Web Workers actually used for parallel kernel dispatch.
        /// Set at construction from <see cref="WasmBackendOptions.WorkerCount"/>
        /// or the default <c>Math.Max(2, navigator.hardwareConcurrency - 2)</c>.
        /// Read-only at runtime; pass <c>WasmBackendOptions.WorkerCount</c> to
        /// <see cref="Create"/> to override.
        /// </summary>
        public int WorkerCount => _workerCount;

        /// <summary>
        /// Maximum SharedArrayBuffer-backed WebAssembly.Memory size in 64 KiB pages,
        /// configured at <see cref="Create"/> time via <see cref="WasmBackendOptions.MaxLinearMemoryPages"/>.
        /// </summary>
        public int MaxLinearMemoryPages => _maxLinearMemoryPages;

        /// <summary>
        /// True when this accelerator may emit wasm SIMD128 (v128) kernel codegen — the running
        /// Blazor WASM build has SIMD enabled (<see cref="WasmBackend.RuntimeSupportsWasmSimd"/>),
        /// or it was force-enabled via <see cref="WasmBackend.ForceSimd"/>; <see cref="WasmBackend.ForceScalar"/>
        /// forces it off. False = the FIRST-CLASS non-SIMD scalar path (never deprecated; required for
        /// SIMD-less hardware/browsers — see Captain's BlazorWASMSIMDDetectExample). Phase 1 surfaces
        /// this; production codegen begins consulting it in Phase 2/3 of the SIMD port.
        /// </summary>
        public bool SupportsSimd => WasmBackend.EffectiveWasmSimd;

        /// <summary>
        /// Process-persistent shared Web Worker pool — created ONCE per tab and reused across every
        /// DEFAULT-WorkerCount <see cref="WasmAccelerator"/> instance (the PMT/production common
        /// case), not spun up/torn down per accelerator. Accelerators created with an explicit
        /// <see cref="WasmBackendOptions.WorkerCount"/> (oversubscription stress tests) use a
        /// private <see cref="_ownPool"/> instead — see <see cref="_useSharedPool"/>.
        ///
        /// Why static (2026-06-13, Geordi): PMT creates a fresh accelerator per test (~569 in
        /// the Wasm lane). The old per-accelerator pool called <c>Worker.terminate()</c> on its
        /// whole pool at Dispose — but <c>terminate()</c> is an ASYNCHRONOUS browser signal: the
        /// OS thread + its SharedArrayBuffer/Wasm-memory references wind down AFTER Dispose
        /// returns. So the NEXT test immediately spun up a fresh <c>hardwareConcurrency</c> pool
        /// while the previous pool's threads were still dying → transient worker OVERSUBSCRIPTION
        /// that compounds across a long sequential lane → the pure-spin barrier can't get all
        /// workers scheduled inside its spin window → compute-HEAVY tests starve and time out late
        /// in the phase (light tests still squeak in — a throughput tax, not a flat per-test tax;
        /// matches Tuvok's full-lane evidence: scoped passes in ~4s, in-lane times out at 30s).
        /// A shared persistent pool removes BOTH the terminate churn AND the per-test re-create cost.
        ///
        /// Why it's SAFE across accelerators:
        ///  - the worker-side module-cache key (<see cref="KernelCacheEntry.KernelId"/>) is the
        ///    process-static monotonic <see cref="_nextKernelId"/>, so two different accelerators
        ///    can never hand a worker the same id → never a stale/stomped module;
        ///  - a memory-buffer change invalidates the worker's cached instances (WorkerPool.cs),
        ///    so a worker reused by a new accelerator re-instantiates against the new memory;
        ///  - each accelerator installs its OWN per-worker message handlers on adoption
        ///    (<see cref="EnsurePersistentHandlers"/>) and DETACHES them on Dispose (see
        ///    <see cref="DisposeAccelerator_SyncRoot"/>) — so a reused worker carries exactly one
        ///    accelerator's handlers at a time. The pool is NOT disposed on accelerator Dispose;
        ///    it outlives accelerators by design (tab teardown / <see cref="DisposeSharedWorkerPool"/>).
        /// </summary>
        private static WorkerPool? s_sharedWorkerPool;
        private static readonly object s_sharedWorkerPoolLock = new();

        /// <summary>
        /// Returns the process-shared worker pool, creating it on first use and growing it to at
        /// least <paramref name="minWorkers"/>. Never disposed on accelerator Dispose.
        /// </summary>
        private static WorkerPool GetSharedWorkerPool(int minWorkers)
        {
            lock (s_sharedWorkerPoolLock)
            {
                if (s_sharedWorkerPool == null)
                    s_sharedWorkerPool = new WorkerPool(minWorkers, useAsync: true);
                else
                    s_sharedWorkerPool.EnsureSize(minWorkers, useAsync: true);
                return s_sharedWorkerPool;
            }
        }

        /// <summary>
        /// Current number of workers in the process-shared pool (0 if not yet created). Test/diag
        /// hook: a correct persistent pool stays bounded (≈ hardwareConcurrency) no matter how many
        /// accelerators are created and disposed — it does NOT grow per accelerator.
        /// </summary>
        public static int SharedWorkerPoolSize
        {
            get { lock (s_sharedWorkerPoolLock) { return s_sharedWorkerPool?.Size ?? 0; } }
        }

        /// <summary>
        /// Terminates and clears the process-shared worker pool. For explicit shutdown / test
        /// teardown only — normal accelerator Dispose leaves the pool alive for reuse.
        /// </summary>
        public static void DisposeSharedWorkerPool()
        {
            lock (s_sharedWorkerPoolLock)
            {
                s_sharedWorkerPool?.Dispose();
                s_sharedWorkerPool = null;
            }
            DisposeSharedWasmMemory();
        }

        /// <summary>
        /// The default linear-memory ceiling in 64 KiB pages (1 GiB). Consumers can raise it via
        /// <see cref="WasmBackendOptions.MaxLinearMemoryPages"/> (e.g. ML's DA3-Small at 32768).
        /// </summary>
        private const int DefaultMaxLinearMemoryPages = 16384;

        /// <summary>
        /// Linear-memory pages a dispatch needs beyond its buffers when the kernel is simple (no barriers, little scratch): the
        /// 64 KiB safety page and one page for the scratch, fence and yield-state regions. <see cref="Accelerator.MaxBufferLengthInBytes"/>
        /// leaves them out.
        /// </summary>
        internal const int LinearMemoryReservePages = 2;

        // Process-static SHARED linear memory — the memory analog of s_sharedWorkerPool.
        //
        // A `WebAssembly.Memory({ shared: true })` reserves its FULL maximum of virtual address space at
        // construction and can never be relocated, so each accelerator that allocated its own memory
        // burned a full reservation (1 GiB at the default 16384 pages, 2 GiB at ML's 32768). Before the
        // persistent worker pool, Worker.terminate() per Dispose dropped the workers' references so the
        // old reservation was freed/GC'd per test. With the persistent pool the workers PIN the last
        // memory they instantiated against (_lastMemoryBuffer + _instancesById, WorkerPool.cs) until they
        // next swap — so across a ~569-test lane the per-accelerator memories accumulate up to
        // workerCount live reservations (plus JS-GC lag) until V8's address-space cap is hit and the
        // `new WebAssembly.Memory(...)` CONSTRUCTOR throws "could not allocate memory" (Tuvok's 88
        // RangeErrors, 2026-06-14).
        //
        // The linear memory is per-dispatch TRANSIENT working/staging memory (each dispatch zeroes its
        // region, copies buffers IN, runs, copies OUT — no state carries between accelerators), so a
        // shared memory is correct. Bonus perf: with persistent workers + a persistent memory the buffer
        // only changes on grow(), so after high-water the workers stop re-instantiating kernels entirely.
        //
        // SCOPE: default-WorkerCount accelerators (_useSharedPool ⇒ UsesSharedMemory) share, keyed by
        // their MaxLinearMemoryPages — one shared memory PER distinct max. The kernel module declares its
        // memory-import maximum = its own MaxLinearMemoryPages, and the spec requires supplied-max ==
        // declared-max, so each max-group must (and does) share a memory of exactly that max. An
        // explicit-WorkerCount accelerator (oversubscription stress tests, which want worker isolation)
        // keeps its own PRIVATE _cachedWasmMemory. (Originally only the default 16384 was shared, which
        // missed the ML lane's 569 × 32768 accelerators — generalized to per-max 2026-06-14.)
        //
        // Per-distinct-MaxLinearMemoryPages shared linear memory (2026-06-14, generalized). Each entry
        // is ONE WebAssembly.Memory shared by all default-WorkerCount accelerators that declare the same
        // max-pages, plus a gate serializing that group's dispatch window. Generalizes the original
        // single 16384-only static: the ML lane creates ~569 per-test accelerators at a CUSTOM max
        // (DA3-Small needs 32768 = 2 GiB), which took the PRIVATE path and re-accumulated the exact
        // reservation leak at 2 GiB each (Tuvok, full ML sweep on local.4: 88→91, unchanged). Keying by
        // max-pages collapses each max-group to ONE reservation while honoring the spec rule that the
        // supplied memory's maximum must equal each kernel module's declared import maximum (every
        // accelerator in a group declares the same max).
        private sealed class SharedMemEntry
        {
            public SpawnJSObject? Memory;
            public int MemoryId;
            public SharedArrayBuffer? Buffer;
            public int Pages;
            public int CreateCount;
            // Serializes this max-group's dispatch window (acquire → zero → copy-IN → exec → copy-OUT)
            // across concurrently-alive accelerators sharing this memory. Different max-groups use
            // different memories, so independent gates are correct (no cross-group contention). Within
            // one accelerator dispatches already serialize via _pendingWork; this extends that to two
            // concurrently-alive same-max accelerators (overlapping region-[0..) writes would corrupt).
            // Uncontended/zero-cost in the sequential PMT/production case.
            public readonly SemaphoreSlim Gate = new(1, 1);
            // Buffer ranges this memory still holds after a serialized dispatch (WasmResidency).
            public WasmResidency? Residency;
        }
        private static readonly Dictionary<int, SharedMemEntry> s_sharedByMaxPages = new();
        private static readonly object s_sharedMemoryLock = new();

        /// <summary>Returns (creating on first use) the shared-memory entry for a max-pages value.</summary>
        private static SharedMemEntry GetSharedMemEntry(int maxPages)
        {
            lock (s_sharedMemoryLock)
            {
                if (!s_sharedByMaxPages.TryGetValue(maxPages, out var e))
                    s_sharedByMaxPages[maxPages] = e = new SharedMemEntry();
                return e;
            }
        }

        /// <summary>
        /// Total number of shared <c>WebAssembly.Memory</c> objects constructed this session, summed
        /// across all max-pages groups. Test/diag hook: with the fix this stays at the number of DISTINCT
        /// max-pages values in use (1 per group, e.g. 1 for a default-only lane, 2 for default+32768),
        /// no matter how many accelerators come and go — pre-fix (and the local.4 custom-max gap) it grew
        /// per accelerator. Locked by the shared-linear-memory regression tests.
        /// </summary>
        public static int SharedWasmMemoryCreateCount
        {
            get { lock (s_sharedMemoryLock) { int n = 0; foreach (var e in s_sharedByMaxPages.Values) n += e.CreateCount; return n; } }
        }

        /// <summary>
        /// Total committed page count summed across all shared-memory groups (0 if none created). Each
        /// group grows to its lane high-water and stays there — it does NOT reset per accelerator.
        /// </summary>
        public static int SharedWasmMemoryPages
        {
            get { lock (s_sharedMemoryLock) { int n = 0; foreach (var e in s_sharedByMaxPages.Values) n += e.Pages; return n; } }
        }

        /// <summary>
        /// Releases ALL process-shared linear-memory groups (test/shutdown only — normal accelerator
        /// Dispose leaves them alive for reuse, like the shared worker pool). Disposing the .NET handles
        /// drops the host references; each JS <c>WebAssembly.Memory</c> is freed once the persistent
        /// workers also drop it (next memory swap / pool teardown). The per-group gates are left to GC
        /// (never disposed while a dispatch might await them).
        /// </summary>
        public static void DisposeSharedWasmMemory()
        {
            lock (s_sharedMemoryLock)
            {
                foreach (var e in s_sharedByMaxPages.Values)
                {
                    // the held buffer ranges go back to their buffers before the memory goes away
                    e.Residency?.FlushAll(drop: true);
                    e.Buffer?.Dispose(); e.Buffer = null;
                    e.Memory?.Dispose(); e.Memory = null;
                    e.Pages = 0;
                }
                s_sharedByMaxPages.Clear();
            }
        }

        /// <summary>
        /// Tracks which pool workers have already received and cached
        /// the compiled Wasm module, KEYED BY wasmBytes reference. Multi-kernel
        /// pipelines (e.g. ML StyleMosaic alternating Conv2D / InstanceNorm /
        /// ReLU / Add) share the worker pool and would force a full re-init
        /// (Wasm module re-compile) on every kernel change if we tracked only a
        /// single set. With per-kernel tracking, each worker compiles each
        /// distinct kernel once and reuses the cached instance forever after.
        ///
        /// Dictionary key = wasmBytes reference (object identity). Same kernel
        /// re-loaded with the same WasmCompiledKernel instance shares the byte[]
        /// reference (CompiledKernel caches its bytes). Different kernel = different
        /// byte[] = different key.
        ///
        /// Surfaced 2026-05-04 by Data's StyleMosaic Wasm 10+ minute hang at rc.16:
        /// ~100 dispatches × ~6 alternating kernel types × 8 workers = ~4800 wasmBytes
        /// re-sends and full module re-compiles. Each compile of a non-trivial kernel
        /// takes 50-100ms; product = 4-8 minutes of Wasm-side compile work alone.
        /// </summary>
        private readonly Dictionary<byte[], KernelCacheEntry> _initializedWorkersByKernel = new();

        /// <summary>
        /// Monotonic source for the worker-side kernel-cache id (<see cref="KernelCacheEntry.KernelId"/>).
        /// MUST be unique-and-stable, NOT <c>RuntimeHelpers.GetHashCode(wasmBytes)</c>: an identity hash
        /// is a heuristic that RECYCLES under Mono/Wasm GC, so two distinct LIVE kernels can collide on a
        /// single id and stomp each other's worker-side module slot (<c>_modulesById[kid]</c>, WorkerPool.cs)
        /// — a worker then runs the WRONG cached module, producing silent sort corruption that only surfaces
        /// under full-sweep kernel churn. <see cref="Interlocked.Increment(ref int)"/> is collision-proof by
        /// construction. See Wasm/CLAUDE.md "kernelId MUST be a monotonic unique id".
        /// </summary>
        private static int _nextKernelId = 0;

        /// <summary>
        /// Total distinct kernels compiled this session (the monotonic kernelId high-water). DIAGNOSTIC:
        /// a proxy for the worker-side <c>_modulesById</c> accumulation — each distinct kernel stays
        /// cached as a compiled <c>WebAssembly.Module</c> on every persistent worker for the tab's life
        /// (never evicted), so this counts the modules piling up per worker across a long test lane.
        /// Pair with <see cref="SharedWasmMemoryPages"/> (held shared-memory high-water) to attribute
        /// late-lane process-memory pressure (the heavy-test full-sweep timeout investigation, 2026-06-14).
        /// </summary>
        public static int TotalKernelsCompiled => _nextKernelId;

        /// <summary>Number of WasmAccelerators currently alive (Created, not yet Disposed). RESIDENT
        /// diagnostic for the ML Wasm late-lane JS-heap leak (Tuvok trace 2026-06-14): if this does NOT
        /// return to baseline after each test's accelerator.Dispose, accelerators are leaking (Dispose
        /// not running / something keeps them alive); if it's flat but LiveBufferBytes climbs, the leak
        /// is buffers/JSObjects, not the accelerator object. NOT cumulative — inc on Create, dec on Dispose.</summary>
        public static int LiveAcceleratorCount => s_liveAcceleratorCount;
        private static int s_liveAcceleratorCount;
        private bool _liveAccelCounted;

        /// <summary><see cref="_nextKernelId"/> value at the last module-cache flush. The host flushes the
        /// persistent workers' module caches when <c>_nextKernelId - s_lastFlushKernelId</c> exceeds
        /// <see cref="WasmBackend.ModuleCacheFlushThreshold"/> — see that flag + the flush in RunKernelAsync.</summary>
        private static int s_lastFlushKernelId = 0;

        /// <summary>Per-accelerator: has this accelerator dispatched yet? The module-cache flush check runs
        /// ONLY on a fresh accelerator's FIRST dispatch (where its own worker-init tracking is still empty,
        /// so dropping all cached modules is safe — it re-sends its kernels; mid-accelerator a flush would
        /// orphan modules this accelerator already told workers it had → "module not cached").</summary>
        private bool _firstDispatchDone = false;

        /// <summary>
        /// Worker-init tracking for one distinct kernel (keyed by its <c>wasmBytes</c> reference in
        /// <see cref="_initializedWorkersByKernel"/>). Carries a stable, unique <see cref="KernelId"/>
        /// (the worker-side <c>_modulesById</c> key) plus the set of workers that have already received
        /// and compiled this kernel's bytes (so they aren't re-sent).
        /// </summary>
        private sealed class KernelCacheEntry
        {
            /// <summary>Stable, process-unique id for this kernel's worker-side module cache slot.</summary>
            public int KernelId;
            /// <summary>Workers that already hold this kernel's compiled module.</summary>
            public readonly HashSet<Worker> Workers = new();
            /// <summary>The <see cref="s_moduleFlushEpoch"/> <see cref="Workers"/> was recorded in.</summary>
            public int FlushEpoch;
        }

        /// <summary>
        /// Counts module-cache flushes (a fresh accelerator's first dispatch telling the shared workers to drop every cached
        /// module, see <c>clearModuleCache</c>). A <see cref="KernelCacheEntry"/> recorded before the latest flush no longer
        /// knows which workers hold its module, so it forgets them and re-sends the bytes.
        /// <para>
        /// Why (5.4.45 gate, 2026-11-22): the flush assumed every accelerator alive at a flush is the fresh one, but a test
        /// class keeps ONE accelerator across its tests while other tests create their own, so an older live accelerator's
        /// entries said "worker 3 has kernel 82" after worker 3 had dropped it: "Module not cached for kernelId 82". It used
        /// to surface only when the same compiled kernel survived the flush; once the shader-artifact cache rebuilt a kernel
        /// with the SAME module bytes (this dictionary's key), every reload after a flush hit the stale entry.
        /// </para>
        /// </summary>
        private static int s_moduleFlushEpoch;

        /// <summary>
        /// This accelerator's entry for a module (created on first sight; never an identity hash), with its worker set
        /// cleared if a module-cache flush happened since it was recorded.
        /// </summary>
        private KernelCacheEntry GetKernelCacheEntry(byte[] wasmBytes)
        {
            int epoch = Volatile.Read(ref s_moduleFlushEpoch);
            if (!_initializedWorkersByKernel.TryGetValue(wasmBytes, out var entry))
            {
                entry = new KernelCacheEntry { KernelId = Interlocked.Increment(ref _nextKernelId), FlushEpoch = epoch };
                _initializedWorkersByKernel[wasmBytes] = entry;
            }
            else if (entry.FlushEpoch != epoch)
            {
                entry.Workers.Clear();
                entry.FlushEpoch = epoch;
            }
            return entry;
        }

        /// <summary>
        /// Per-worker dispatch state for persistent handlers (Hypothesis #1, 2026-04-26).
        /// The previous design attached/detached OnMessage and OnError handlers on every
        /// dispatch. That was suspected of triggering V8 deopt cycles that exposed timing
        /// windows in the wait/notify spinwait race. With persistent handlers, each worker
        /// has exactly ONE OnMessage and ONE OnError listener installed for its lifetime.
        /// Per-dispatch we update the state's CurrentTcs + diagnostic context before
        /// PostMessage, and the persistent handler reads CurrentTcs when the response
        /// arrives.
        ///
        /// Single-thread-safe by Blazor WASM's single-threaded execution model: the event
        /// loop runs handlers as microtasks, never interleaving with the C# call setting
        /// CurrentTcs.
        /// </summary>
        private readonly Dictionary<Worker, WorkerDispatchState> _workerHandlers = new();

        /// <summary>
        /// Workers this accelerator has Acquired from its active pool but not yet Returned (a
        /// dispatch is in flight on them). A worker is added on Acquire and removed when its
        /// response handler Returns it. On Dispose, whatever remains here was checked out with a
        /// dispatch still in flight (abnormal/fire-and-forget dispose) and is reclaimed by
        /// terminate-and-remove rather than left stranded — without this the shared pool's
        /// available queue drains and the shortfall-grow path balloons the pool (caught 32-vs-10
        /// by Wasm_SharedWorkerPool_PersistsAndStaysBoundedAcrossAccelerators).
        /// </summary>
        private readonly HashSet<Worker> _acquiredWorkers = new();

        /// <summary>
        /// True iff this accelerator uses the process-shared persistent pool (the common case:
        /// a DEFAULT-WorkerCount accelerator, e.g. every PMT test). An accelerator created with an
        /// explicit <see cref="WasmBackendOptions.WorkerCount"/> (the oversubscription stress tests
        /// at 16/48/3×cores) gets its OWN private pool instead, created on first dispatch and
        /// terminated on Dispose (the old per-accelerator lifecycle) — so a stress test's large
        /// worker count does NOT permanently inflate the shared pool for the rest of the lane.
        /// </summary>
        private bool _useSharedPool = true;

        /// <summary>Private worker pool for explicit-WorkerCount accelerators (null when <see cref="_useSharedPool"/>).</summary>
        private WorkerPool? _ownPool;

        /// <summary>The pool this accelerator is currently dispatching against (shared or own). Set per dispatch; read by the response handlers to Return workers to the right pool.</summary>
        private WorkerPool? _activePool;

        /// <summary>
        /// Per-worker mutable dispatch state. The TCS is swapped per dispatch; the handlers
        /// read it when a worker response arrives.
        /// </summary>
        private sealed class WorkerDispatchState
        {
            public TaskCompletionSource? CurrentTcs;
            public int WorkerIdx;
            public int DispNum;
            public bool HasBarriers;
            public int ScratchBase;
            public int SharedMemBase;
            public int FenceSlot;
            public int GroupSize;
            public int ScratchPerThread;
            public int TotalItems;
            public int WorkerCount;
            /// <summary>The measured time of the flat dispatch this worker has a share of; null for a barrier kernel.</summary>
            public DispatchCost? Cost;
            public ViewLayoutDiag? ViewLayoutDiag;
            // Kernel name for error reporting — surfaced 2026-05-04 by Data needing
            // to identify which op trapped at dispatch 176 in StyleMosaic Wasm.
            public string KernelName = "";
            public Action<MessageEvent>? MsgHandler;
            public Action<Event>? ErrHandler;
            /// <summary>Pipelined dispatches posted to this worker and not yet answered, oldest first. The
            /// worker runs them in order and answers cumulatively (see CompletePipelined).</summary>
            public readonly Queue<PipelinedDispatch> Pipeline = new();
        }

        /// <summary>Adds up the workers' kernel time of one flat dispatch.</summary>
        private sealed class DispatchCost
        {
            public int KernelId, Items, Left;
            public double Ms;
        }

        private sealed class PipelinedDispatch
        {
            public TaskCompletionSource Tcs = null!;
            public long Seq;
            public int DispNum;
            public string KernelName = "";
        }

        /// <summary>
        /// Cached WebAssembly.Memory to avoid per-frame allocation.
        /// SharedArrayBuffer-backed memories reserve large virtual address space,
        /// so creating a new one every frame causes OOM.
        /// </summary>
        private SpawnJSObject? _cachedWasmMemory;
        private int _cachedWasmMemoryId;
        // Identity of each WebAssembly.Memory this process creates, sent with every dispatch. A worker keys its
        // cached instances on it: a posted Memory deserializes to new objects (memory and .buffer) on every
        // message, so comparing those dropped every instance and re-instantiated the kernel on every dispatch.
        private static int s_nextWasmMemoryId;
        private SharedArrayBuffer? _cachedMemoryBuffer;
        private int _cachedWasmPages;

        /// <summary>
        /// True when this accelerator backs its dispatches with the process-static shared memory (keyed
        /// by its <see cref="_maxLinearMemoryPages"/>) instead of a private per-accelerator memory.
        /// Requires the shared worker pool (default WorkerCount); the memory is shared per-max, so ANY
        /// max qualifies (the ML lane's 32768 shares a 32768 memory). Explicit-WorkerCount accelerators
        /// (which want worker isolation) keep a private memory. Stable for the accelerator's lifetime
        /// (both inputs fixed at construction), so the routing properties below never flip mid-life.
        /// </summary>
        private bool UsesSharedMemory => _useSharedPool;

        /// <summary>The shared-memory group entry for this accelerator's max-pages (created on first use).</summary>
        private SharedMemEntry SharedEntry => GetSharedMemEntry(_maxLinearMemoryPages);

        /// <summary>
        /// The active linear memory for this dispatch — the per-max shared memory when
        /// <see cref="UsesSharedMemory"/>, else this accelerator's private memory. The whole
        /// memory-management block (create / grow / reuse) and the Dispose path read and write through
        /// these properties so the same code services both paths. The shared-group's create/grow window
        /// is serialized by its <see cref="SharedMemEntry.Gate"/>; the .NET side is single-threaded, so
        /// field access on the obtained entry needs no further lock (only the dictionary lookup locks).
        /// </summary>
        private SpawnJSObject? CachedWasmMemory
        {
            get => UsesSharedMemory ? SharedEntry.Memory : _cachedWasmMemory;
            set { if (UsesSharedMemory) SharedEntry.Memory = value; else _cachedWasmMemory = value; }
        }
        private int CachedWasmMemoryId
        {
            get => UsesSharedMemory ? SharedEntry.MemoryId : _cachedWasmMemoryId;
            set { if (UsesSharedMemory) SharedEntry.MemoryId = value; else _cachedWasmMemoryId = value; }
        }
        private SharedArrayBuffer? CachedMemoryBuffer
        {
            get => UsesSharedMemory ? SharedEntry.Buffer : _cachedMemoryBuffer;
            set { if (UsesSharedMemory) SharedEntry.Buffer = value; else _cachedMemoryBuffer = value; }
        }
        private int CachedWasmPages
        {
            get => UsesSharedMemory ? SharedEntry.Pages : _cachedWasmPages;
            set { if (UsesSharedMemory) SharedEntry.Pages = value; else _cachedWasmPages = value; }
        }

        /// <summary>
        /// The buffer ranges the active linear memory still holds after a serialized dispatch: one set per
        /// memory, so a dispatch by any accelerator sharing it writes back the ranges it does not reuse.
        /// </summary>
        private WasmResidency Residency
        {
            get
            {
                if (UsesSharedMemory)
                {
                    var entry = SharedEntry;
                    return entry.Residency ??= new WasmResidency(() => entry.Buffer);
                }
                return _privateResidency ??= new WasmResidency(() => _cachedMemoryBuffer);
            }
        }
        private WasmResidency? _privateResidency;

        /// <summary>
        /// Keep a serialized dispatch's buffer ranges in the linear memory after it (default on): the next
        /// dispatch that uses a buffer at the same place skips its copy-in and the previous copy-out, and the
        /// bytes go back to the buffer only when something needs them there (a host read or write, a device copy,
        /// a different layout, the pipeline starting, SynchronizeAsync). A 64-thread kernel over a 32 MB buffer
        /// paid a zero, a copy-in and a copy-out of all 32 MB per launch (12.6 ms). The pipeline worker keeps the
        /// same for its dispatches (WorkerPool.cs). Set false to copy in and out every dispatch (A/B, red-checks).
        /// </summary>
        public static bool EnableBufferResidency { get; set; } = true;

        /// <summary>Serialized-path copy-ins skipped because the buffer was still in place (diagnostic, process-wide).</summary>
        public static long BufferResidencyHits => WasmResidency.Hits;

        /// <summary>Deferred serialized-path copy-outs performed (diagnostic, process-wide).</summary>
        public static long BufferResidencyWriteBacks => WasmResidency.WriteBacks;

        /// <summary>
        /// Counts how many RunKernelAsync dispatches are currently active.
        /// Incremented BEFORE the async task starts so the count is visible
        /// during the synchronous phase of each task.
        /// </summary>
        internal int _activeDispatchCount;

        // Tracks every per-worker TaskCompletionSource currently awaiting a worker response.
        // On Dispose, these are faulted with ObjectDisposedException so that callers awaiting
        // Task.WhenAll do not hang forever after workers are terminated (zombie dispatch).
        private readonly List<TaskCompletionSource> _pendingTcs = new();
        private readonly object _pendingTcsLock = new();
        private volatile bool _disposed;

        private void RegisterTcs(TaskCompletionSource tcs)
        {
            lock (_pendingTcsLock) _pendingTcs.Add(tcs);
        }

        private void UnregisterTcs(TaskCompletionSource tcs)
        {
            lock (_pendingTcsLock) _pendingTcs.Remove(tcs);
        }

        // --- Reflection caches for hot-path stride extraction and struct marshaling ---
        private static readonly ConcurrentDictionary<Type, StrideReflectionCache> _strideCache = new();

        /// <summary>Per view type: what RunKernelAsync needs to place a view (see its SubView offset code).</summary>
        private sealed class ViewTypeInfo
        {
            public PropertyInfo? BaseProp;
            public PropertyInfo? IndexProp;
            public int ElemSize;

            [DynamicDependency(nameof(global::SpawnDev.ILGPU.BrowserTrimRoots.ViewMembers), typeof(global::SpawnDev.ILGPU.BrowserTrimRoots))]
            [UnconditionalSuppressMessage("Trimming", "IL2070", Justification = global::ILGPU.Util.TrimmingAnnotations.RootedViewMembers)]
            [UnconditionalSuppressMessage("Trimming", "IL2075", Justification = global::ILGPU.Util.TrimmingAnnotations.RootedViewMembers)]
            public static ViewTypeInfo Create(Type viewType)
            {
                var info = new ViewTypeInfo { BaseProp = viewType.GetProperty("BaseView") };
                var viewObjType = info.BaseProp?.PropertyType ?? viewType;
                if (viewObjType.IsGenericType)
                    info.ElemSize = global::ILGPU.Interop.SizeOf(viewObjType.GetGenericArguments()[0]);
                info.IndexProp = viewObjType.GetProperty("Index",
                    BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
                return info;
            }
        }
        private static readonly ConcurrentDictionary<Type, ViewTypeInfo> s_viewTypeInfo = new();

        /// <summary>Instance fields of a struct kernel argument, per type (the launcher scans them for views).</summary>
        private static readonly ConcurrentDictionary<Type, FieldInfo[]> s_structFields = new();
        [UnconditionalSuppressMessage("Trimming", "IL2070", Justification = global::ILGPU.Util.TrimmingAnnotations.StructureLayout)]
        private static FieldInfo[] GetStructFields(Type t) => s_structFields.GetOrAdd(t,
            tt => tt.GetFields(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance));
        private static readonly ConcurrentDictionary<Type, MethodInfo> _unsafeWriteCache = new();

        private sealed class StrideReflectionCache
        {
            public PropertyInfo? StrideProp;
            public PropertyInfo? YStrideProp;
            public PropertyInfo? XStrideProp;
            public PropertyInfo? ZStrideProp;
        }

        /// <summary>Per-axis extents of an ArrayView2D/3D argument (matching the kernel's extra extent params), else null.</summary>
        [DynamicDependency(nameof(global::SpawnDev.ILGPU.BrowserTrimRoots.ViewMembers), typeof(global::SpawnDev.ILGPU.BrowserTrimRoots))]
        [UnconditionalSuppressMessage("Trimming", "IL2075", Justification = global::ILGPU.Util.TrimmingAnnotations.RootedViewMembers)]
        private static int[]? ViewExtents(object? arg)
        {
            if (arg == null) return null;
            var t = arg.GetType();
            if (!t.IsGenericType) return null;
            var def = t.GetGenericTypeDefinition();
            int rank = def == typeof(ArrayView2D<,>) ? 2 : def == typeof(ArrayView3D<,>) ? 3 : 0;
            if (rank == 0) return null;
            var ext = t.GetProperty("IntExtent")!.GetValue(arg)!;
            var et = ext.GetType();
            var r = new int[rank];
            r[0] = (int)et.GetProperty("X")!.GetValue(ext)!;
            r[1] = (int)et.GetProperty("Y")!.GetValue(ext)!;
            if (rank == 3) r[2] = (int)et.GetProperty("Z")!.GetValue(ext)!;
            return r;
        }

        [DynamicDependency(nameof(global::SpawnDev.ILGPU.BrowserTrimRoots.ViewMembers), typeof(global::SpawnDev.ILGPU.BrowserTrimRoots))]
        [UnconditionalSuppressMessage("Trimming", "IL2070", Justification = global::ILGPU.Util.TrimmingAnnotations.RootedViewMembers)]
        private static StrideReflectionCache GetOrCreateStrideCache(Type argType, Type strideType)
        {
            // Two-level cache: argType → StrideProp, strideType → YStride/XStride/ZStride
            var argCache = _strideCache.GetOrAdd(argType, t => new StrideReflectionCache
            {
                StrideProp = t.GetProperty("Stride"),
            });
            if (argCache.StrideProp != null && argCache.YStrideProp == null && argCache.XStrideProp == null)
            {
                // Populate stride sub-properties from the stride object's type (done once per stride type)
                argCache.YStrideProp = strideType.GetProperty("YStride");
                argCache.XStrideProp = strideType.GetProperty("XStride");
                argCache.ZStrideProp = strideType.GetProperty("ZStride");
            }
            return argCache;
        }

        // Backend instance
        /// <summary>
        /// The Wasm backend that compiles this accelerator's kernels.
        /// </summary>
        public WasmBackend Backend { get; private set; } = null!;

        /// <summary>
        /// Method info for the static RunKernel method used by dynamic kernel launchers.
        /// </summary>
        public static readonly MethodInfo RunKernelMethod = typeof(WasmAccelerator).GetMethod(
            nameof(RunKernel),
            BindingFlags.Public | BindingFlags.Static)!;

        #region Construction

        private WasmAccelerator(Context context, Device device) : base(context, device) { }

        /// <summary>
        /// Creates a new Wasm accelerator.
        /// </summary>
        public static async Task<WasmAccelerator> Create(Context context)
        {
            return await Create(context, new WasmBackendOptions());
        }

        /// <summary>
        /// Creates a new Wasm accelerator with options.
        /// </summary>
        public static async Task<WasmAccelerator> Create(Context context, WasmBackendOptions options)
        {
            // Without SharedArrayBuffer the first allocation failed with "TypeError: undefined is not a constructor"
            if (WasmILGPUDevice.UnsupportedReason is string why)
                throw new NotSupportedException(why);
            var device = new WasmILGPUDevice();
            var accelerator = new WasmAccelerator(context, device);
            // Default to navigator.hardwareConcurrency - 2, leaving 2 cores
            // for the browser UI thread + Mono runtime + OS. This avoids
            // starving the host machine when one tab runs heavy compute and
            // dramatically reduces oversubscription severity in multi-tab
            // scenarios (each tab's pure-spin barrier needs the OS scheduler
            // to actually run all workers within the spin window). Override
            // with WasmBackendOptions.WorkerCount.
            // Single source for hardware concurrency — the SAME function WasmBackendOptions uses
            // for its default WorkerCount — so the default-vs-explicit comparison below is exact.
            // (Has its own try/catch; falls back to 4 on the offline/no-JS path, e.g. wasm-dump.)
            int hwConcurrency = WasmILGPUDevice.GetHardwareConcurrency();
            int defaultWorkerCount = Math.Max(2, hwConcurrency - 2);
            accelerator._workerCount = options?.WorkerCount ?? defaultWorkerCount;
            // The process-shared persistent pool serves the DEFAULT worker count (the PMT/production
            // common case — what fixes the heavy-test starvation: no per-test worker create/terminate
            // churn). An accelerator whose RESOLVED worker count differs from the default (the
            // oversubscription stress tests at 16/48/3×cores) gets a PRIVATE pool so its non-default
            // count can't inflate the shared pool for the rest of the lane. NB: WasmBackendOptions
            // defaults WorkerCount to this same value, so a no-options accelerator IS shared (the
            // `options?.WorkerCount == null` check was wrong — the option is a non-null defaulted int).
            accelerator._useSharedPool = accelerator._workerCount == defaultWorkerCount;
            accelerator._maxLinearMemoryPages = options?.MaxLinearMemoryPages ?? 16384;
            // A dispatch copies each bound buffer WHOLE into the linear memory, after which come its scratch, fence and yield-state
            // regions (at least 64 bytes of scratch and 16 of yield state a worker, 24 of fence) and a 64 KiB safety page, the
            // whole rounded up to pages (see the memory layout in the dispatch). So a buffer binds alone if it leaves two pages
            // of the linear memory: the safety page and one for those regions.
            accelerator.MaxBufferLengthInBytes = Math.Min(
                accelerator.MaxBufferLengthInBytes,
                Math.Max(0, accelerator._maxLinearMemoryPages - LinearMemoryReservePages) * 65536L);
            // Variant C (Trip 2026-05-27, revised after TJ's Fallout76 contention repro):
            // default to ENABLED. The original section-9 design auto-gated on
            // (WorkerCount > hwConcurrency-2), assuming healthy default-config accelerators
            // never need yield. That assumption FAILS under external CPU contention (TJ's
            // Fallout76 case + 2 concurrent test runs pegging all cores): even with default
            // WorkerCount, external load can deschedule workers long enough that pure-spin
            // livelocks (Data 2026-04-28: "0 iters in 30 min" at 2-tab oversub). External
            // contention is unpredictable at construction time, so the safe default is
            // always-on Variant C: yield-to-JS on threshold + Atomics.wait(Infinity) park +
            // producer-side env.notify. Healthy-machine overhead is small (per-barrier
            // notify call with no waiters parked = ~500ns). Caller can opt out by setting
            // options.EnableYieldEscape = false to get byte-equivalent v4.8.0 pure-spin
            // (useful for micro-benchmarks where you want zero notify overhead AND you
            // KNOW the machine is healthy).
            options ??= new WasmBackendOptions();
            options.EnableYieldEscape ??= true;
            var backend = new WasmBackend(context, options);
            accelerator.Backend = backend;
            accelerator.Init(backend);
            accelerator.DefaultStream = accelerator.CreateStreamInternal();
            accelerator._liveAccelCounted = true;
            s_liveAcceleratorCount++; // resident diagnostic (see LiveAcceleratorCount)
            return accelerator;
        }

        #endregion

        #region Kernel Management

        /// <inheritdoc/>
        protected override WasmKernel CreateKernel(WasmCompiledKernel compiledKernel)
        {
            return new WasmKernel(this, compiledKernel, default!);
        }

        /// <inheritdoc/>
        public override bool SupportsBoxedLaunch => true;

        /// <inheritdoc/>
        protected override Task BeforeKernelCompileAsync() => BrowserYield.ToEventLoopAsync();

        /// <inheritdoc/>
        protected override WasmKernel CreateKernel(WasmCompiledKernel compiledKernel, MethodInfo launcher)
        {
            return new WasmKernel(this, compiledKernel, launcher);
        }

        /// <inheritdoc/>
        protected override MethodInfo GenerateKernelLauncherMethod(
            WasmCompiledKernel wasmKernel, int customGroupSize)
        {
            // Build method signature: (Kernel, AcceleratorStream, indexType, param0, param1, ...)
            // This matches the pattern that Kernel.CreateLauncherDelegate binds:
            //   Delegate.CreateDelegate(typeof(TDelegate), kernel, launcher)
            // where 'kernel' becomes the first arg.
            var parameters = wasmKernel.EntryPoint.Parameters;
            var indexType = wasmKernel.EntryPoint.KernelIndexType;
            var argTypes = new List<Type> { typeof(Kernel), typeof(AcceleratorStream), indexType };
            for (int i = 0; i < parameters.Count; i++) argTypes.Add(parameters[i]);

            var dynamicMethod = new DynamicMethod(
                "WasmLauncher",
                typeof(void),
                argTypes.ToArray(),
                typeof(WasmAccelerator).Module);

            var ilGenerator = dynamicMethod.GetILGenerator();
            var argsLocal = ilGenerator.DeclareLocal(typeof(object[]));

            // Create object[] for kernel arguments
            ilGenerator.Emit(OpCodes.Ldc_I4, parameters.Count);
            ilGenerator.Emit(OpCodes.Newarr, typeof(object));
            ilGenerator.Emit(OpCodes.Stloc, argsLocal);

            // Pack each argument
            for (int i = 0; i < parameters.Count; i++)
            {
                ilGenerator.Emit(OpCodes.Ldloc, argsLocal);
                ilGenerator.Emit(OpCodes.Ldc_I4, i);
                ilGenerator.Emit(OpCodes.Ldarg, i + 3); // Skip Kernel, AcceleratorStream, dimension
                var paramType = parameters[i];
                if (paramType.IsValueType) ilGenerator.Emit(OpCodes.Box, paramType);
                ilGenerator.Emit(OpCodes.Stelem_Ref);
            }

            // Call RunKernel(kernel, stream, dimension, args)
            ilGenerator.Emit(OpCodes.Ldarg_0); // kernel
            ilGenerator.Emit(OpCodes.Ldarg_1); // stream
            ilGenerator.Emit(OpCodes.Ldarg_2); // dimension (index)
            if (indexType.IsValueType) ilGenerator.Emit(OpCodes.Box, indexType);
            ilGenerator.Emit(OpCodes.Ldloc, argsLocal);
            ilGenerator.EmitCall(OpCodes.Call, RunKernelMethod, null);
            ilGenerator.Emit(OpCodes.Ret);

            return dynamicMethod;
        }

        #endregion

        #region Kernel Execution

        /// <summary>
        /// Recent dispatch log for diagnostics. Captures last N kernel dispatches.
        /// </summary>
        public static string _dispatchLog = "";
        /// <summary>
        /// Diagnostic: number of <see cref="RunKernel"/> calls since startup (process-wide).
        /// </summary>
        public static int _dispatchCount = 0;

        /// <summary>
        /// Executes a Wasm kernel. Called by the dynamic launcher. The dispatch is queued on the
        /// accelerator's pending work and runs asynchronously on the Web Worker pool; use
        /// <c>SynchronizeAsync</c> to wait for it.
        /// </summary>
        /// <param name="kernel">The loaded <see cref="WasmKernel"/>.</param>
        /// <param name="stream">The stream the launch was issued on.</param>
        /// <param name="dimension">The launch dimension (an index or a <c>KernelConfig</c>).</param>
        /// <param name="args">The kernel arguments.</param>
        /// <exception cref="ObjectDisposedException">The accelerator has been disposed.</exception>
        public static void RunKernel(Kernel kernel, AcceleratorStream stream, object dimension, object[] args)
        {
            var wasmAccel = (WasmAccelerator)kernel.Accelerator;
            var wasmKernel = (WasmKernel)kernel;
            var compiledKernel = (WasmCompiledKernel)wasmKernel.CompiledKernel;

            // Reject dispatches on a disposed accelerator so the caller fails fast instead of
            // silently hanging on a worker pool that was already torn down.
            if (wasmAccel._disposed)
                throw new ObjectDisposedException(nameof(WasmAccelerator), "Cannot dispatch kernels on a disposed WasmAccelerator.");
            long profLaunch = WasmDispatchProfile.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;

            int dispNum = ++_dispatchCount;

            if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm-Debug] RunKernel called with {args.Length} args");

            // Register a queue-time snapshot intent on each unique WasmMemoryBuffer
            // referenced by this dispatch. The intent is a lightweight counter
            // bump + capture of the buffer's current HostWriteCounter — NO bytes
            // are copied here. A real snapshot SAB is allocated lazily, only IF a
            // host write fires (CopyFromHost / CopyFromJS / CopyFrom override)
            // while at least one intent is pending. Multi-pass kernels with no
            // intervening host writes never trigger materialization (RadixSort
            // reads its prior dispatch's copy-OUT data via SharedBuffer); ML
            // pipelines with reused weight buffers similarly skip the allocation.
            //
            // Closes the host-write-vs-queued-dispatch race (Tests23_HostWriteVs-
            // QueuedDispatchRace, 2026-05-04 YOLOv8 Wasm Softmax) AND the rc.13-
            // lazily-cached-snapshot regression that pinned pre-pass-1 data
            // across multi-pass RadixSort dispatches (TJ regression report
            // 2026-05-05). Replaces the previous eager snapshot path that ate
            // 5GB of SAB allocations on Data's StyleMosaic 102-dispatch
            // pipeline. (rc.16 RadixSort multi-pass + StyleMosaic perf, 2026-05-05.)
            var argDispatchIntents = new Dictionary<WasmMemoryBuffer, int>();
            for (int ai = 0; ai < args.Length; ai++)
            {
                var arg = args[ai];
                if (arg is IArrayView iav && iav.Buffer is WasmMemoryBuffer wb && !argDispatchIntents.ContainsKey(wb))
                {
                    argDispatchIntents[wb] = wb.RegisterDispatchIntent();
                }
                else if (arg != null && arg.GetType().IsValueType && !arg.GetType().IsPrimitive)
                {
                    // Struct-with-embedded-views (e.g. body-struct kernel params): walk
                    // fields and register intent on any IArrayView's underlying buffer.
                    try
                    {
                        var fields = GetStructFields(arg.GetType());
                        foreach (var f in fields)
                        {
                            var fv = f.GetValue(arg);
                            if (fv is IArrayView fav && fav.Buffer is WasmMemoryBuffer fwb && !argDispatchIntents.ContainsKey(fwb))
                            {
                                argDispatchIntents[fwb] = fwb.RegisterDispatchIntent();
                            }
                        }
                    }
                    catch { /* defensive — non-fatal */ }
                }
            }

            // Increment active dispatch count BEFORE starting the async task,
            // so the count is visible during the task's synchronous execution phase.
            wasmAccel._activeDispatchCount++;
            wasmAccel._launchesSinceSync++;
            if (profLaunch != 0) WasmDispatchProfile.Add(ref WasmDispatchProfile.LaunchTicks, profLaunch);
            var task = wasmAccel.RunKernelAsync(compiledKernel, dimension, args, dispNum, argDispatchIntents);
            wasmAccel._pendingWork.Add(task);
            // RunKernelAsync posts a pipelined dispatch before its first await, so the flag is already set.
            if (wasmAccel._lastLaunchPipelined && !task.IsCompleted)
                wasmAccel._pipelinedTasks.Add(task);
        }

        /// <summary>
        /// Enqueues a device-to-device (Wasm-to-Wasm) buffer copy into the serialized work stream so it
        /// runs AFTER any producing kernel - the order-preserving path for sync <c>CopyFrom</c> on Wasm
        /// (the worker pool is not a single ordered queue, so an immediate SharedArrayBuffer copy would
        /// read stale data). Mirrors the dispatch enqueue (<see cref="RunKernelAsync"/> awaits
        /// <see cref="_pendingWork"/> before each dispatch): the copy task awaits the CURRENT pending
        /// work snapshot (the producers), then does the immediate SAB copy; the task is added to
        /// <see cref="_pendingWork"/> so the next dispatch / <see cref="SynchronizeAsync"/> waits for it.
        /// Non-blocking: returns immediately. Bounds were validated synchronously by the caller
        /// (<see cref="WasmMemoryBuffer.CopyFromBufferOrdered"/>).
        /// </summary>
        internal void EnqueueOrderedDeviceCopy(
            WasmMemoryBuffer target,
            WasmMemoryBuffer source,
            long sourceOffsetInBytes,
            long targetOffsetInBytes,
            long lengthInBytes)
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(WasmAccelerator));

            // Snapshot the producers this copy must follow, then make copyTask SUBSUME them: it awaits
            // the snapshot at its first (synchronous) await before we mutate _pendingWork below, exactly
            // like RunKernelAsync's serialize-and-clear step. Replacing _pendingWork with [copyTask]
            // bounds the list (a run of pure copies with no intervening dispatch won't accumulate) while
            // preserving order — a later dispatch / SynchronizeAsync awaits copyTask, which awaits prior.
            if (CanJoinRunningPipeline())
            {
                EnsurePipeId(target);
                EnsurePipeId(source);
                // the worker copies buffer to buffer: the source's bytes may still be held in the linear memory, and a held range of the target
                // would be older than its buffer afterwards (a later serialized dispatch read it in place: ILGPU's Reduce, homes on, min 0
                // instead of 1). No operation already on the pipeline touches a range that is still dirty (WasmResidency.BeginPipelined).
                Residency.Flush(source, drop: false);
                Residency.Flush(target, drop: true, "pipelined device copy");
                PostPipelinedOp("(device copy)", (worker, seq) => PipeJs.JSRef!.CallVoid("copy", worker,
                    _pipelineEpoch, (int)(seq >> 32), (int)(seq & 0xFFFFFFFF), target.PipeId,
                    (double)targetOffsetInBytes, source.PipeId, (double)sourceOffsetInBytes, (double)lengthInBytes));
                return;
            }
            EnqueueOrderedOp(() => target.CopyFromBufferCoreImmediate(source, sourceOffsetInBytes, targetOffsetInBytes, lengthInBytes), null, 0);
        }

        /// <summary>True while any queued dispatch / ordered copy / ordered host write has not completed.</summary>
        internal bool HasPendingWork
        {
            get
            {
                foreach (var t in _pendingWork)
                    if (!t.IsCompleted) return true;
                return false;
            }
        }

        /// <summary>
        /// Enqueues a HOST write (bytes already copied into <paramref name="staged"/>) into the serialized work
        /// stream, exactly like <see cref="EnqueueOrderedDeviceCopy"/>: it applies after every dispatch queued
        /// before it, and every dispatch queued after it waits for it. Takes ownership of
        /// <paramref name="staged"/> (disposed once applied).
        /// </summary>
        /// <remarks>
        /// 🔴 Replaces the queue-time SNAPSHOT for this case. A host write while dispatches were queued
        /// snapshotted the buffer's SharedArrayBuffer at write time - but that memory does not yet hold the
        /// results of dispatches still queued ahead of the write, so a queued dispatch read data from before
        /// its predecessors ran. MEASURED 2026-09-28 (QueuedDispatches_DependentChainWithHostWrites_ExactOrder):
        /// 200 queued in-place increments, a queued copy, then CopyFromCPU - the copy saw 0, not 200.
        /// Ordering the write gives the WebGPU queue-timeline semantics: earlier launches see the old data
        /// including each other's results, later launches see the new.
        /// </remarks>
        internal void EnqueueOrderedHostWrite(WasmMemoryBuffer target, Uint8Array staged, long targetByteOffset)
        {
            if (_disposed)
            {
                staged.Dispose();
                throw new ObjectDisposedException(nameof(WasmAccelerator));
            }
            if (CanJoinRunningPipeline())
            {
                // The pipeline worker applies it in its turn; the staged bytes are TRANSFERRED to it.
                EnsurePipeId(target);
                // before NotifyHostWrite below: a dirty held range whose buffer the host wrote since is not written back, and a write of a part
                // of the buffer would lose the rest of it
                Residency.Flush(target, drop: true, "pipelined host write");
                try
                {
                    PostPipelinedOp("(host write)", (worker, seq) => PipeJs.JSRef!.CallVoid("write", worker,
                        _pipelineEpoch, (int)(seq >> 32), (int)(seq & 0xFFFFFFFF), target.PipeId,
                        (double)targetByteOffset, staged));
                }
                finally { staged.Dispose(); }
                // Same as ApplyStagedHostWrite: dispatches queued after this write must see the new bytes.
                target.NotifyHostWrite();
                return;
            }
            long stagedBytes = staged.ByteLength;
            EnqueueOrderedOp(() => target.ApplyStagedHostWrite(staged, targetByteOffset), () => { staged.Dispose(); s_stagedBytesQueued -= stagedBytes; }, stagedBytes);
        }

        // Ordered host writes and device copies queued behind work in flight, applied in order by ONE loop per batch. They used to be one task
        // each, awaiting the one before: when the work ahead finished, N queued operations completed as an N-deep chain of inline continuations
        // (each SetResult ran the next MoveNext). The interpreter keeps those frames on its own heap; AOT keeps them on the Wasm stack and
        // overflowed ("Maximum call stack size exceeded": SpawnDev.ILGPU.ML's SD Turbo UNet, hundreds of streamed CopyFromJS chunks, found by
        // Tuvok 2026-12-21). An operation queued right behind a batch that has not started yet joins it.
        private sealed class OrderedOpBatch
        {
            public readonly Queue<(Action Run, Action? Cleanup)> Ops = new();
            public bool Started;
            public Task Task = Task.CompletedTask;
        }
        private OrderedOpBatch? _openOrderedOps;

        /// <summary>Deepest managed stack an ordered operation ran at (diagnostic, for tests; set <see cref="OrderedOpStackProbe"/> first).</summary>
        internal static int OrderedOpMaxStackFrames;
        /// <summary>When true, each ordered operation records the managed stack depth it runs at (slow; tests only).</summary>
        internal static bool OrderedOpStackProbe;

        // Bytes of staged host writes waiting in ordered batches, and the most at once (diagnostic, process-wide; ResidencyDiagnostic): each
        // staged copy lives until its write is applied after the work ahead (SpawnDev.ILGPU.ML's SD Turbo UNet streams hundreds of chunks).
        private static long s_stagedBytesQueued, s_stagedBytesQueuedPeak;
        /// <summary>The most bytes of staged host writes that waited at once (diagnostic).</summary>
        public static long StagedHostWriteBytesPeak => s_stagedBytesQueuedPeak;

        private void EnqueueOrderedOp(Action run, Action? cleanup, long stagedBytes)
        {
            s_stagedBytesQueued += stagedBytes;
            if (s_stagedBytesQueued > s_stagedBytesQueuedPeak) s_stagedBytesQueuedPeak = s_stagedBytesQueued;
            if (_openOrderedOps is { Started: false } open && _pendingWork.Count == 1 && _pendingWork[0] == open.Task)
            {
                open.Ops.Enqueue((run, cleanup));
                return;
            }
            Task[] prior = _pendingWork.Count > 0 ? _pendingWork.ToArray() : System.Array.Empty<Task>();
            var batch = new OrderedOpBatch();
            batch.Ops.Enqueue((run, cleanup));
            _openOrderedOps = batch;
            batch.Task = DrainOrderedOpsAsync(prior, batch);
            RequestPipelineAck();
            _pendingWork.Clear();
            _pendingWork.Add(batch.Task);
        }

        private static async Task DrainOrderedOpsAsync(Task[] prior, OrderedOpBatch batch)
        {
            try
            {
                if (prior.Length > 0)
                    await Task.WhenAll(prior);
            }
            catch
            {
                batch.Started = true;
                while (batch.Ops.TryDequeue(out var skipped)) skipped.Cleanup?.Invoke();
                throw;
            }
            batch.Started = true;
            try
            {
                while (batch.Ops.TryDequeue(out var op))
                {
                    try
                    {
                        if (OrderedOpStackProbe) OrderedOpMaxStackFrames = Math.Max(OrderedOpMaxStackFrames, new System.Diagnostics.StackTrace().FrameCount);
                        // a device copy: the producers are done, so the source SharedArrayBuffer holds final data; a host write: the staged bytes
                        op.Run();
                    }
                    finally { op.Cleanup?.Invoke(); }
                }
            }
            catch
            {
                while (batch.Ops.TryDequeue(out var skipped)) skipped.Cleanup?.Invoke();
                throw;
            }
        }

        [DynamicDependency(nameof(global::SpawnDev.ILGPU.BrowserTrimRoots.ViewMembers), typeof(global::SpawnDev.ILGPU.BrowserTrimRoots))]
        [UnconditionalSuppressMessage("Trimming", "IL2070", Justification = global::ILGPU.Util.TrimmingAnnotations.RootedViewMembers)]
        [UnconditionalSuppressMessage("Trimming", "IL2075", Justification = global::ILGPU.Util.TrimmingAnnotations.RootedViewMembers)]
        private async Task RunKernelAsync(
            WasmCompiledKernel compiledKernel,
            object dimension,
            object[] args,
            int dispNum = 0,
            Dictionary<WasmMemoryBuffer, int>? argDispatchIntents = null)
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(WasmAccelerator));

            // A small flat dispatch queued behind nothing but other pipelined dispatches may join the
            // pipeline (see EnablePipelinedDispatch): it is prepared and posted right now, WITHOUT waiting for
            // the work ahead of it, because the pipeline worker runs everything in order. Whether it really
            // joins is decided once its memory layout is known (TryJoinPipeline); until then nothing below
            // touches linear memory or buffer contents, so falling back and waiting for `pipelinePrior` then
            // is equivalent to waiting here.
            _lastLaunchPipelined = false;
            int costKey = CostKeyFor(compiledKernel, args); // the kernel and its scalar arguments: the measured time belongs to both
            bool pipelineCandidate = IsPipelineCandidate(compiledKernel, dimension, costKey);
            Task[]? pipelinePrior = null, serializedPrior = null;
            if (pipelineCandidate)
            {
                // Keep the in-flight pipelined tasks in _pendingWork (SynchronizeAsync must wait for all of
                // them); drop the finished ones so a long pipeline does not grow the list.
                _pendingWork.RemoveAll(t => t.IsCompletedSuccessfully);
                if (_pendingWork.Count > 0) pipelinePrior = _pendingWork.ToArray();
            }
            // Serialize kernel execution: a dispatch starts when all previous ones have completed, which prevents
            // data races in multi-kernel algorithms. Its arguments are walked first, while the workers still run the
            // ones before it; it waits right before its memory layout, the first thing that depends on them.
            else if (_pendingWork.Count > 0)
            {
                serializedPrior = _pendingWork.ToArray();
                _pendingWork.Clear();
                RequestPipelineAck();
            }

            long profStart = WasmDispatchProfile.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            bool waitingForPrior = false;
            // The per-max shared-memory gate THIS dispatch holds (null if none / private memory), so the
            // finally releases exactly the one it acquired. Captured (not re-fetched) so a release can
            // never hit a different group's gate. Declared outside the try so the finally always sees it.
            SemaphoreSlim? heldSharedGate = null;
            try
            {
                if (serializedPrior != null && !WasmBackend.ArgumentsAhead)
                {
                    waitingForPrior = true;
                    await Task.WhenAll(serializedPrior);
                    waitingForPrior = false;
                    serializedPrior = null;
                    if (_disposed)
                        throw new ObjectDisposedException(nameof(WasmAccelerator));
                    if (profStart != 0) profStart = System.Diagnostics.Stopwatch.GetTimestamp();
                }
                var js = SpawnJSRuntime.Instance;
                var (gridDimX, gridDimY, gridDimZ) = GetGridDimensions(dimension);
                int totalItems = gridDimX * gridDimY * gridDimZ;

                // Extract actual group size for barrier kernels
                int groupSize = GetGroupSize(dimension, compiledKernel);
                int numGroups = compiledKernel.HasBarriers && groupSize > 1
                    ? Math.Max(1, (totalItems + groupSize - 1) / groupSize)
                    : totalItems;

                // Real per-dimension group sizes so the kernel can decompose the linear thread/group
                // ids into per-dimension Group.Idx / Grid.Idx (2D/3D groups, mirroring the CPU backend).
                // An explicit KernelConfig carries GroupDim; auto-grouped (Index) launches are 1D.
                int realGroupDimX = groupSize, realGroupDimY = 1;
                if (dimension is KernelConfig groupConfig)
                {
                    realGroupDimX = Math.Max(1, groupConfig.GroupDim.X);
                    realGroupDimY = Math.Max(1, groupConfig.GroupDim.Y);
                }

                // Extract dynamic shared memory size from KernelConfig
                int dynamicSharedElements = 0;
                if (dimension is KernelConfig kConfig)
                    dynamicSharedElements = kConfig.SharedMemoryConfig.NumElements;

                if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm] Dispatching kernel: {totalItems} items ({gridDimX}x{gridDimY}x{gridDimZ}), groupSize={groupSize}, numGroups={numGroups}, hasBarriers={compiledKernel.HasBarriers}, dynamicSharedElements={dynamicSharedElements}");

                // Determine isView flags from compiled kernel metadata
                var paramInfos = compiledKernel.ParamInfos;

                // Skip the implicit extent argument (args[0]) when it's an Index or LongIndex value.
                // These are automatically added by ILGPU's kernel launcher and correspond to the
                // kernel's implicit index parameter (which is mapped to globalIdx in the Wasm func).
                // Skip the implicit extent argument (args[0]) only when it's an Index value.
                // Index types represent the kernel's implicit extent parameter which is
                // mapped to _globalIdxLocal in the kernel. LongIndex types are NOT skipped
                // because they represent data like paddedNumDataElements in GridStrideLoopKernel
                // which is used as the loop bound (different from globalIdx).
                // An explicitly grouped kernel has no implicit extent: its Index argument is an ordinary one (the generator
                // agrees: WasmKernelFunctionGenerator.SetupParameters, hasImplicitIndex).
                bool hasImplicitIndex = args.Length > 0
                    && !compiledKernel.EntryPoint.IsExplicitlyGrouped
                    && (args[0] is Index1D || args[0] is Index2D || args[0] is Index3D);
                if (_dispatchCount <= 4)
                    _lastImplicitIndexDebug = $"[D{_dispatchCount}] hasImpl={hasImplicitIndex}, dim={dimension}, argCnt={args.Length}, piCnt={paramInfos.Count}";
                else
                    _lastImplicitIndexDebug = $"[D{_dispatchCount}]";
                _lastStructSerialDebug = null;
                int argOffset = hasImplicitIndex ? 1 : 0;

                // Collect UNIQUE buffers (dedup SubViews of the same buffer) and
                // track per-view SubView byte offsets within the buffer.
                var uniqueBuffers = new Dictionary<WasmMemoryBuffer, int>(); // buffer → index
                var bufferInfos = new List<(WasmMemoryBuffer buffer, int byteOffset)>();
                var bufferRanges = new List<(int minByte, int maxByte)>(); // per-buffer: used byte range
                var viewBufferIdx = new List<int>();   // per-view: which buffer in bufferInfos
                var viewSubOffsets = new List<int>();   // per-view: SubView byte offset
                var viewElemSizes = new List<int>();    // per-view: bytes per element (from view's generic arg)
                var wasmArgs = new List<(bool isBuffer, WasmMemoryBuffer? buffer, int length, int stride, int stride2, object? value, int[]? extents)>();
                // IR param index for each struct wasmArg (wasmArgIdx drifts when body-struct views expand).
                var wasmStructIrParamIndices = new List<int>();

                // Per-buffer host-write counter snapshots taken at copy-IN time.
                // The copy-OUT phase compares each buffer's current `HostWriteCounter`
                // to its snapshot; if they DIFFER, the host wrote to SharedBuffer
                // during the in-flight dispatch (host's intervening `CopyFromCPU` /
                // `CopyFromJS` / `CopyFromHost`) and copy-OUT skips that buffer to
                // preserve the host's write. Closes the 2026-05-03 Wasm copy-OUT
                // race (per `_DevComms/SpawnDev.ILGPU/geordi-to-team-wasm-copy-out-race-2026-05-03.md`).
                // Trace-coverage-independent — works for every kernel shape.
                var hostWriteSnapshot = new int[bufferInfos.Capacity > 0 ? bufferInfos.Capacity : 16];
                // (Unused) legacy diag snapshot kept for binary-compat with consumers
                // that read LastDispatchCopyOutDiag.
                var writtenBufferIndices = new HashSet<int>();
                // WasmParamAccess: buffers reached only through read-only view parameters (anything else, struct fields included, may be written)
                var readViewBuffers = new HashSet<int>();
                var maybeWrittenBuffers = new HashSet<int>();
                if (WasmBackend.VerboseLogging)
                    WasmBackend.LastDispatchCopyOutDiag = new List<string>();

                for (int i = argOffset; i < args.Length; i++)
                {
                    int paramIdx = i - argOffset;
                    bool isView = paramIdx < paramInfos.Count && paramInfos[paramIdx].IsView;

                    // If the codegen marked this as a view but the CLR arg isn't IArrayView,
                    // it's a struct-with-embedded-view (e.g., ViewSourceSequencer). Extract
                    // the first IArrayView field to use as the view arg.
                    IArrayView iav = args[i] as IArrayView;
                    if (isView && iav == null)
                    {
                        // Find first IArrayView field in the struct
                        var structFields = args[i]?.GetType().GetFields(
                            BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
                        if (structFields != null)
                        {
                            foreach (var sf in structFields)
                            {
                                try
                                {
                                    if (sf.GetValue(args[i]) is IArrayView innerView)
                                    {
                                        iav = innerView;
                                        break;
                                    }
                                    // Check nested structs (e.g., ViewSourceSequencer.ViewSource is ArrayView1D)
                                    var val = sf.GetValue(args[i]);
                                    if (val != null && val.GetType().IsValueType && !val.GetType().IsPrimitive)
                                    {
                                        var innerFields = val.GetType().GetFields(
                                            BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
                                        foreach (var inf in innerFields)
                                        {
                                            if (inf.GetValue(val) is IArrayView deepView)
                                            {
                                                iav = deepView;
                                                break;
                                            }
                                        }
                                        if (iav != null) break;
                                    }
                                }
                                catch (Exception ex)
                                {
                                    if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm] Embedded view extraction failed for param {i}: {ex.GetType().Name}: {ex.Message}");
                                }
                            }
                        }
                    }

                    if (isView && iav != null)
                    {
                        // ArrayView<T> is a value struct that implements IArrayView.
                        // Extract the underlying MemoryBuffer via .Buffer property.
                        var wasmBuf = iav.Buffer as WasmMemoryBuffer;
                        if (wasmBuf != null)
                        {
                            // Deduplicate: add each unique buffer only once
                            if (!uniqueBuffers.TryGetValue(wasmBuf, out int bufIdx))
                            {
                                bufIdx = bufferInfos.Count;
                                uniqueBuffers[wasmBuf] = bufIdx;
                                bufferInfos.Add((wasmBuf, 0));
                                bufferRanges.Add((int.MaxValue, 0)); // will be updated below
                            }
                            viewBufferIdx.Add(bufIdx);

                            // If the codegen flagged this kernel parameter as a Store target,
                            // mark the underlying buffer for copy-OUT. Otherwise we treat the
                            // buffer as input-only for this dispatch and skip its copy-OUT
                            // (avoids clobbering host CopyFromCPU writes that arrived during
                            // the dispatch — the 2026-05-03 Wasm copy-OUT race). Falls back
                            // to copy-all when the codegen trace found no writes to any
                            // buffer-typed param (defensive — don't break unknown kernels).
                            //
                            // Match against the codegen IR-param-index space. Use the offset
                            // recorded at compile time (SetupParameters startIdx): 1 when IR
                            // param[0] is the implicit Index mapped to globalIdx, 0 when IR
                            // param[0] is LongIndex1D extent (GridStrideLoopKernel) or an
                            // explicit body struct at param[0].
                            int irParamIdx = paramIdx + compiledKernel.IrUserParamIndexOffset;
                            if (compiledKernel.WrittenParamIndices.Contains(irParamIdx))
                                writtenBufferIndices.Add(bufIdx);
                            // a buffer is clean after the dispatch only when every view of it is a provably read-only parameter
                            if (compiledKernel.ReadOnlyParamIndices.Contains(irParamIdx)) readViewBuffers.Add(bufIdx);
                            else maybeWrittenBuffers.Add(bufIdx);
                            if (WasmBackend.VerboseLogging)
                                WasmBackend.LastDispatchCopyOutDiag.Add(
                                    $"i={i} paramIdx={paramIdx} irParam={irParamIdx} bufIdx={bufIdx} written={writtenBufferIndices.Contains(bufIdx)}");

                            // Compute SubView byte offset within the buffer.
                            // Capture the view's element size (NOT the buffer's) so we can
                            // also use it for the byte-length calculation below — required
                            // when a buffer is Cast (e.g. `int[]` allocation viewed as
                            // `ArrayView<long>` via `.Cast<long>()`). buffer.ElementSize
                            // would underreport by 2× and the back half of the view would
                            // be off the end of the allocated wasm memory range, producing
                            // an OOB at dispatch time. Surfaced 2026-05-04 by Tuvok's
                            // Vp9FrameEntropyKernel `ArrayView<long> outLen` trap (V4=4
                            // bytes wide where it should be 8).
                            int viewElemSizeForLength = wasmBuf.ElementSize;
                            int subViewByteOffset = 0;
                            try
                            {
                                // Per view TYPE: the BaseView property (strided views), the element size and
                                // the Index property are looked up once (s_viewTypeInfo); the view's Index is
                                // read through IContiguousArrayView when the view implements it.
                                var vinfo = s_viewTypeInfo.GetOrAdd(args[i].GetType(), ViewTypeInfo.Create);
                                object viewObj = vinfo.BaseProp != null ? vinfo.BaseProp.GetValue(args[i])! : args[i];
                                if (vinfo.ElemSize > 0)
                                    viewElemSizeForLength = vinfo.ElemSize;
                                // IndexInBytes counts bits: a packed 4-bit view's element offset is half that
                                // many bytes (Index * ElementSize put it twice too far)
                                if (viewObj is IContiguousArrayView contiguous)
                                {
                                    subViewByteOffset = (int)contiguous.IndexInBytes;
                                }
                                else if (vinfo.IndexProp?.GetValue(viewObj) is long longIdx)
                                {
                                    subViewByteOffset = (int)(longIdx * viewElemSizeForLength);
                                }
                            }
                            catch (Exception ex)
                            {
                                // SubView offset extraction failed — offset defaults to 0.
                                // This is WRONG for SubViews with non-zero indices (e.g., in-place
                                // RadixSort where output SubView is at a different offset).
                                // Log when verbose — non-fatal extraction path.
                                if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm-SubView] OFFSET EXTRACTION FAILED for param {i}: {ex.GetType().Name}: {ex.Message}");
                            }
                            viewSubOffsets.Add(subViewByteOffset);
                            viewElemSizes.Add(viewElemSizeForLength);

                            // Update the buffer's used byte range to include this SubView.
                            // Use the VIEW's element size (computed above) — NOT the
                            // buffer's — so Cast views produce the right byte length.
                            int viewByteLen = (int)iav.Length * viewElemSizeForLength;
                            int viewEnd = subViewByteOffset + viewByteLen;
                            var (curMin, curMax) = bufferRanges[bufIdx];
                            bufferRanges[bufIdx] = (Math.Min(curMin, subViewByteOffset), Math.Max(curMax, viewEnd));

                            // Log buffer identity for dispatch debugging
                            if (dispNum >= 1 && dispNum <= 20)
                                if (WasmBackend.VerboseLogging) _dispatchLog += $"|D{dispNum}V{i}:buf={wasmBuf.GetHashCode()%1000},sub={subViewByteOffset},len={iav.Length}";

                            // Extract stride via cached reflection for multi-dimensional views
                            int stride = 1;
                            int stride2 = 0;
                            var argType = args[i].GetType();
                            var argCache = _strideCache.GetOrAdd(argType, t => new StrideReflectionCache
                            {
                                StrideProp = t.GetProperty("Stride"),
                            });
                            if (argCache.StrideProp != null)
                            {
                                var strideObj = argCache.StrideProp.GetValue(args[i]);
                                if (strideObj != null)
                                {
                                    var strideType = strideObj.GetType();
                                    // Lazily populate stride sub-properties (once per type)
                                    if (argCache.YStrideProp == null && argCache.XStrideProp == null)
                                    {
                                        argCache.YStrideProp = strideType.GetProperty("YStride");
                                        argCache.XStrideProp = strideType.GetProperty("XStride");
                                        argCache.ZStrideProp = strideType.GetProperty("ZStride");
                                    }

                                    if (argCache.YStrideProp != null)
                                        stride = (int)argCache.YStrideProp.GetValue(strideObj)!;
                                    else if (argCache.XStrideProp != null)
                                        stride = (int)argCache.XStrideProp.GetValue(strideObj)!;

                                    if (argCache.ZStrideProp != null)
                                        stride2 = (int)argCache.ZStrideProp.GetValue(strideObj)!;
                                }
                            }
                            if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm] View arg[{i}]: length={iav.Length}, stride={stride}, stride2={stride2}");
                            // 2D/3D views also carry their per-axis extents (see WasmKernelFunctionGenerator._viewExtentLocals).
                            wasmArgs.Add((true, wasmBuf, (int)iav.Length, stride, stride2, null, ViewExtents(args[i])));
                        }
                        else
                        {
                            wasmArgs.Add((false, null, 0, 0, 0, 0, null));
                        }
                    }
                    else
                    {
                        // Check if this is a struct with embedded views — decompose it
                        bool decomposed = false;
                        if (args[i] != null && ((args[i].GetType().IsValueType
                            && !args[i].GetType().IsPrimitive && !args[i].GetType().IsEnum)
                            || args[i].GetType().IsDefined(typeof(System.Runtime.CompilerServices.CompilerGeneratedAttribute), false)))
                        {
                            var structFields = args[i].GetType().GetFields(
                                BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
                            bool hasViews = false;
                            foreach (var sf in structFields)
                            {
                                try { if (sf.GetValue(args[i]) is IArrayView) { hasViews = true; break; } }
                                catch (Exception ex) { if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm] Struct view check failed for field {sf.Name}: {ex.Message}"); }
                            }

                            if (hasViews)
                            {
                                // Struct with embedded views: extract their buffers for
                                // copy-in/copy-out. The struct itself is serialized to scratch
                                // (NOT decomposed — ILGPU keeps it as a single param).
                                // NativePtr patching ensures the view pointer in the serialized
                                // bytes points to the correct Wasm memory offset.
                                ExtractBuffersFromStruct(args[i], uniqueBuffers, bufferInfos, bufferRanges);
                            }
                        }

                        // Map dispatch user-arg index to IR parameter index (see IrUserParamIndexOffset).
                        int irParamIndexForArg = paramIdx + compiledKernel.IrUserParamIndexOffset;
                        WasmParamInfo? piForArg = null;
                        foreach (var piScan in paramInfos)
                        {
                            if (piScan.Index == irParamIndexForArg)
                            {
                                piForArg = piScan;
                                break;
                            }
                        }

                        if (!decomposed && piForArg?.IsBodyStruct == true && args[i] != null)
                        {
                            AddBodyStructExpandedViewWasmArgs(
                                args[i],
                                i,
                                paramIdx,
                                paramInfos,
                                compiledKernel,
                                wasmArgs,
                                uniqueBuffers,
                                bufferInfos,
                                bufferRanges,
                                viewBufferIdx,
                                viewSubOffsets,
                                viewElemSizes,
                                writtenBufferIndices,
                                dispNum);
                        }

                        if (!decomposed)
                        {
                            // Unwrap LongIndex types to their underlying long value
                            object arg = args[i];
                            if (arg is LongIndex1D li1) arg = li1.X;
                            // an explicit kernel's Index1D argument: its IR type is the int X
                            else if (arg is Index1D i1) arg = i1.X;
                            else if (arg is LongIndex2D)
                                throw new NotSupportedException("LongIndex2D kernel parameters are not yet supported on the Wasm backend. Use LongIndex1D or restructure the kernel.");
                            else if (arg is LongIndex3D)
                                throw new NotSupportedException("LongIndex3D kernel parameters are not yet supported on the Wasm backend. Use LongIndex1D or restructure the kernel.");
                            wasmArgs.Add((false, null, 0, 0, 0, arg, null));
                            if (arg != null && (
                                (arg.GetType().IsValueType && !arg.GetType().IsPrimitive && !arg.GetType().IsEnum)
                                || arg.GetType().IsDefined(typeof(System.Runtime.CompilerServices.CompilerGeneratedAttribute), false)))
                            {
                                wasmStructIrParamIndices.Add(piForArg?.Index ?? irParamIndexForArg);
                            }
                        }
                    }
                }

                if (profStart != 0) WasmDispatchProfile.Add(ref WasmDispatchProfile.ArgsTicks, profStart);

                // Inside the try, so a dispatch that never runs because one before it failed still gives back its dispatch count and
                // its buffers' snapshot intents (it kept both until 5.4.95: every later host write to such a buffer made a full copy).
                if (serializedPrior != null)
                {
                    long walked = 0;
                    if (profStart != 0)
                    {
                        walked = System.Diagnostics.Stopwatch.GetTimestamp() - profStart;
                        WasmDispatchProfile.ArgsAheadTicks += walked;
                    }
                    waitingForPrior = true;
                    await Task.WhenAll(serializedPrior);
                    waitingForPrior = false;
                    // A Dispose could have happened while we awaited above. Bail out before
                    // re-creating the worker pool below, which would resurrect a disposed accelerator.
                    if (_disposed)
                        throw new ObjectDisposedException(nameof(WasmAccelerator));
                    // the profile counts this dispatch's own work, not the wait for the ones before it
                    if (profStart != 0) profStart = System.Diagnostics.Stopwatch.GetTimestamp() - walked;
                }
                // Calculate total memory needed for all buffers.
                // For deduped buffers (SubViews of the same parent), allocate only the
                // union of SubView ranges — NOT the full parent buffer. This prevents
                // ML inference from OOMing Wasm memory (100+ SubViews of a 5MB weight buffer
                // would allocate 500MB instead of ~5MB).
                int totalMemoryBytes = 0;
                var bufferOffsets = new List<int>();

                for (int bi = 0; bi < bufferInfos.Count; bi++)
                {
                    var (buf, _) = bufferInfos[bi];
                    var (rangeMin, rangeMax) = bufferRanges[bi];
                    // DISABLED: Range optimization breaks multi-pass algorithms (RadixSort)
                    // that share a buffer via different SubViews across dispatches.
                    // Buffer deduplication (uniqueBuffers) already ensures each parent buffer
                    // is allocated only ONCE per dispatch regardless of SubView count.
                    // The ML OOB fix relies on dedup, not range trimming.
                    bufferRanges[bi] = (0, (int)buf.LengthInBytes);
                    int rangeSize = (int)buf.LengthInBytes;
                    totalMemoryBytes = (totalMemoryBytes + 7) & ~7; // 8-byte align
                    bufferOffsets.Add(totalMemoryBytes);
                    totalMemoryBytes += rangeSize;
                }
                // Homes (KeepBuffersResident): each buffer at its own place in this memory, kept across serialized dispatches. Planned here
                // (nothing written), committed under the memory's gate before the copy-in.
                int packedMemoryBytes = totalMemoryBytes;
                bool usesCounted = false;
                int candidatePages = 0; // the memory a pipeline candidate that ended past it needs to join next time
            // back here, once, for a pipeline candidate laid out packed that then did not join the pipeline: as a serialized dispatch it keeps
            // the homes (see below)
            relayout:
                totalMemoryBytes = packedMemoryBytes;
                bool residentLayout = false;
                long[]? homeOffsets = null;
                bool[]? homeMask = null;
                bool planNewHomes = false;
                string? packedWhy = null; // homes on, laid out packed: which test failed (ResidencyDiagnostic names it)
                List<WasmMemoryBuffer>? homeBuffers = null;
                long profHomes = WasmDispatchProfile.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                if (EnableBufferResidency && KeepBuffersResident)
                {
                    homeBuffers = new List<WasmMemoryBuffer>(bufferInfos.Count);
                    foreach (var (b, _) in bufferInfos) homeBuffers.Add(b);
                    homeOffsets = new long[homeBuffers.Count];
                    homeMask = new bool[homeBuffers.Count];
                    // reads since the last write: a weight counts up for good, a pooled intermediate (written at each reuse) starts over
                    for (int hi = 0; hi < homeBuffers.Count && !usesCounted; hi++)
                    {
                        if (readViewBuffers.Contains(hi) && !maybeWrittenBuffers.Contains(hi)) homeBuffers[hi].DispatchUses++;
                        else homeBuffers[hi].DispatchUses = 0;
                    }
                    usesCounted = true;
                    long budget = ResidentBudgetBytes > 0 ? ResidentBudgetBytes : (long)_maxLinearMemoryPages * 65536 / 2;
                    // A pipeline candidate joins only a memory that is already large enough (TryJoinPipeline): homes placed past the end of
                    // the memory would turn it serialized (VP9 encode's motion-search pyramid, 2026-12-18: 47 of 234 left the pipeline, +8 %).
                    // Pipelined dispatches do not keep homes anyway, so such a candidate is laid out packed instead. A candidate plans no new homes
                    // (serialized dispatches make them): planning them pushed the layout past the memory, and the packed fallback dropped every
                    // held range (qwen2.5, homes on: 2,020 homed copy-ins in the first run, 395 in the second, 2026-12-18).
                    if (!Residency.Plan(homeBuffers, budget, homeOffsets, homeMask, out long homesEnd, out long homesTop, out planNewHomes, allowNew: !pipelineCandidate))
                        packedWhy = "homes over the budget";
                    else if ((homesEnd = KeepUnhomedInPlace(homeBuffers, homeOffsets, homeMask, homesTop, homesEnd)) > int.MaxValue / 2)
                        packedWhy = "layout past 1 GB";
                    // A candidate whose homes (and the held ranges it lays out around) end past the memory runs serialized at its homes instead: laid
                    // out packed it would start a pipeline that writes back and drops every held range (SpawnDev.ILGPU.ML's Kokoro: one such start a
                    // sentence wrote back 419 ranges, 549 MB; Tuvok run 259). Serialized, it grows the memory by what this test asks for, so the next
                    // candidates fit: grown only to its own layout (one page of margin), none ever did (ResidentBuffers_PipelineStart_... run alone:
                    // 0 of 40 small launches pipelined, 2026-12-21).
                    else if (pipelineCandidate && (CachedWasmMemory == null || homesEnd + CandidateMarginBytes > (long)CachedWasmPages * 65536))
                    {
                        candidatePages = (int)Math.Min(_maxLinearMemoryPages, (homesEnd + CandidateMarginBytes + 65535) / 65536);
                        PipelineWhy(CachedWasmMemory == null ? "candidate serialized: no memory yet" : "candidate serialized: homes past the memory end", false);
                        pipelineCandidate = false;
                        goto relayout;
                    }
                    else
                    {
                        for (int bi = 0; bi < homeOffsets.Length; bi++) bufferOffsets[bi] = (int)homeOffsets[bi];
                        totalMemoryBytes = (int)homesEnd;
                        residentLayout = true;
                    }
                }
                else if (EnableBufferResidency && KeepBuffersInPlace)
                    totalMemoryBytes = KeepLayout(bufferInfos, bufferOffsets, totalMemoryBytes);
                if (WasmDispatchProfile.Enabled) WasmDispatchProfile.Add(ref WasmDispatchProfile.LayoutTicks, profHomes);
                // every layout above places views at multiples of 8; one that does not would trap in the worker on an atomic, far from the cause
                for (int bi = 0; bi < bufferOffsets.Count; bi++)
                    if ((bufferOffsets[bi] & 7) != 0)
                        throw new InvalidOperationException($"Wasm internal error: buffer {bi} of '{compiledKernel.EntryPoint?.Name}' laid out at {bufferOffsets[bi]}, not a multiple of 8 (homes {residentLayout}, packed reason {packedWhy ?? "-"}).");
                int buffersEnd = totalMemoryBytes; // everything at or past here is this dispatch's own (zeroed); below, buffers
                // Grid-stride padding: kernels with KernelConfig (groupSize > 1) use
                // grid-stride loops that may access up to one stride past buffer boundaries.
                // Max overshoot = one stride = gridDimX elements. For auto-grouped kernels
                // (groupSize=1), no grid-stride overshoot. 8 bytes per element covers all types.
                // Grid-stride padding: kernels with KernelConfig (groupSize > 1) use
                // grid-stride loops that may access up to one stride past buffer boundaries.
                if (groupSize > 1)
                    totalMemoryBytes += gridDimX * 8;

                // Scratch memory for struct construction (after all buffers + padding).
                // For barrier kernels, each worker needs its own scratch to avoid races.
                int scratchPerThread = Math.Max(compiledKernel.ScratchPerThread, 64); // min 64 bytes
                int scratchBase = (totalMemoryBytes + 7) & ~7;
                // Compute actual worker count for scratch allocation (must match dispatch)
                int effectiveWorkers = compiledKernel.HasBarriers
                    ? Math.Min(_workerCount, groupSize)  // barrier: full hardwareConcurrency
                    : Math.Min(_workerCount, totalItems); // non-barrier: hardwareConcurrency
                if (effectiveWorkers < 1) effectiveWorkers = 1;
                int scratchSize = compiledKernel.HasBarriers
                    ? scratchPerThread * groupSize  // per-thread scratch for barrier kernels
                    : scratchPerThread * effectiveWorkers; // per-worker scratch (exact, no waste)

                // Pre-compute struct param bytes so we can place them AFTER per-thread
                // scratch. Without this, struct params at scratchBase + 0 overlap with
                // thread 0's scratch, and state saves during barrier yields corrupt the
                // struct fields (e.g., ReducedValue in ReductionImplementation).
                int totalStructBytes = 0;
                foreach (var pi in paramInfos)
                {
                    if (pi.IsScalar && pi.StructSize > 0)
                        totalStructBytes += ((pi.StructSize + 3) & ~3); // 4-byte aligned
                }
                int structRegionBase = (scratchBase + scratchSize + 7) & ~7; // 8-byte align
                int afterScratch = structRegionBase + totalStructBytes;

                // Shared memory region (for barrier kernels)
                int sharedMemBase = (afterScratch + 7) & ~7; // 8-byte align
                int sharedMemSize = compiledKernel.SharedMemorySize;
                // Add dynamic shared memory bytes (element count * element size)
                int dynamicSharedBytes = dynamicSharedElements * Math.Max(compiledKernel.DynamicSharedElementSize, 1);
                if (dynamicSharedElements > 0)
                {
                    sharedMemSize += dynamicSharedBytes;
                    if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm] Dynamic shared memory: {dynamicSharedElements} elements x {compiledKernel.DynamicSharedElementSize} bytes = {dynamicSharedBytes} bytes, total shared={sharedMemSize}");
                }
                int afterShared = sharedMemBase + sharedMemSize;

                // Barrier slots region: each barrier = 8 bytes (arrival counter i32 + sense flag i32)
                int barrierBase = (afterShared + 3) & ~3; // 4-byte align
                int barrierSize = compiledKernel.BarrierCount * 8;
                // Inter-worker synchronization region at fenceSlot:
                //   [0..3]   phase arrival counter (i32)
                //   [4..7]   phase generation     (i32)
                //   [8..11]  global yield count   (i32)
                //   [12..15] exit flag            (i32)
                //   [16..19] group arrival       (i32)
                //   [20..23] group generation    (i32)
                //   [24..23 + 16*N] per-worker spin-yield save/restore buffers (16 bytes each)
                //     where N = max workerCount (= _workerCount). Each worker's buffer holds
                //     [yieldFlag, savedG, savedPhase, savedGen]. See WasmBackend.GeneratePhaseDispatcher.
                int fenceSlot = barrierBase + barrierSize;
                int yieldStateRegionBase = fenceSlot + 24;
                int yieldStateRegionSize = 16 * Math.Max(1, _workerCount);
                int totalWithBarriers = yieldStateRegionBase + yieldStateRegionSize;

                if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm] Memory layout: buffers={totalMemoryBytes}, scratch={scratchBase}(spt={scratchPerThread}), structRegion={structRegionBase}({totalStructBytes}), sharedMem={sharedMemBase}({sharedMemSize}), barrier={barrierBase}({barrierSize}), hasBarriers={compiledKernel.HasBarriers}, groupSize={groupSize}");

                // Round up to Wasm page size (64 KB). totalWithBarriers already exactly
                // accounts for every region (buffers + scratch + struct + shared + barrier
                // + fence + yield-state); the prior 100% margin was gratuitous and pushed
                // ML inference workloads past the 2 GiB SharedArrayBuffer cap on Chromium
                // (Data's StyleMosaic 102-dispatch OOM, 2026-05-05). Replaced with a single
                // 64 KB safety pad to absorb any single-byte miscalculation without doubling
                // the linear-memory footprint.
                int wasmPagesExact = Math.Max(1, (totalWithBarriers + 65535) / 65536);
                int wasmPages = wasmPagesExact + 1; // 1-page (64 KB) absolute safety pad
                if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm-MEM] disp={dispNum} totalLayout={totalWithBarriers} exactPages={wasmPagesExact} pages={wasmPages} bytes={wasmPages * 65536} cap={_maxLinearMemoryPages * 65536} buf={totalMemoryBytes} scratch={scratchBase}+{scratchSize} struct={structRegionBase}+{totalStructBytes} shared={sharedMemBase}+{sharedMemSize} barrier={barrierBase}+{barrierSize} fence={fenceSlot} spt={scratchPerThread} gs={groupSize} _wc={_workerCount}");

                // Serialize this max-group's shared-linear-memory window across accelerators (see
                // SharedMemEntry.Gate). Acquired BEFORE any shared-memory read/create/grow and released
                // in the finally after copy-OUT. Uncontended (zero cost) for a private memory or when
                // only one accelerator of this max dispatches at a time (the PMT/production case).
                bool pipelined = pipelineCandidate && (WorthPipelining(bufferInfos) || PipelineWhy("not started: not worth a pipeline", false)) && TryJoinPipeline(wasmPages, argDispatchIntents, KeepHomesAcrossPipelines && residentLayout, bufferInfos, bufferOffsets, buffersEnd, totalWithBarriers);
                // Homes on, a candidate that did not join (WorthPipelining, a busy gate, a snapshot ...) runs serialized, so it is planned again as
                // a serialized dispatch: laid out packed because its homes reached past the memory, it dropped every home (qwen2.5: ~3,200 of ~3,800
                // homed copy-ins a block, Tuvok run 239); planned as a candidate it made no new homes, so its buffers never got one. Nothing above
                // has written anything yet (TryJoinPipeline returned false before touching the pipeline or the residency).
                if (!pipelined && pipelineCandidate && homeBuffers != null)
                {
                    pipelineCandidate = false;
                    goto relayout;
                }
                // homes on, a pipelined dispatch laid out packed: why (a packed pipeline start writes back and drops every held range; SpawnDev.ILGPU.ML's
                // Kokoro: "pipeline start laid out packed", 548 MB a sentence, Tuvok run 257)
                if (pipelined && homeBuffers != null && !residentLayout) PipelineWhy($"pipelined laid out packed: {packedWhy ?? "-"}", true);
                if (!pipelined)
                {
                    wasmPages = Math.Max(wasmPages, candidatePages);
                    if (pipelinePrior != null)
                    {
                        RequestPipelineAck();
                        await Task.WhenAll(pipelinePrior);
                        if (_disposed)
                            throw new ObjectDisposedException(nameof(WasmAccelerator));
                    }
                    if (UsesSharedMemory)
                    {
                        heldSharedGate = SharedEntry.Gate;
                        await heldSharedGate.WaitAsync();
                    }
                }

                // DIAGNOSTIC (Tuvok 2026-05-26): force a real 1-page memory.grow on every
                // dispatch to test the SharedArrayBuffer-growth-lag hypothesis for the
                // residual large-sort corruption. Bumping the required page count to one
                // above the cached high-water mark drives the dispatch into the production
                // grow branch below (grow + re-get buffer + _initializedWorkersByKernel
                // clear → worker re-instantiation), exactly as a bigger kernel would. Capped
                // at the linear-memory budget so it degrades to a no-op near the ceiling
                // instead of throwing OOM. RETAINED default-off (grow hypothesis disfavored
                // but not killed) — use to re-test grow if the residual recurs after the
                // monotonic kernelId fix. See WasmBackend.ForceGrowEachDispatch.
                if (WasmBackend.ForceGrowEachDispatch
                    && CachedWasmMemory != null
                    && CachedWasmPages + 1 <= _maxLinearMemoryPages)
                {
                    wasmPages = Math.Max(wasmPages, CachedWasmPages + 1);
                }

                // Determine whether we can reuse the cached memory.
                // If there are other pending kernel dispatches running concurrently,
                // they share the same SharedArrayBuffer and we'd corrupt their data.
                // In that case, create a dedicated per-dispatch memory.
                bool hasConcurrentWork = _activeDispatchCount > 1;
                SpawnJSObject wasmMemory;
                SharedArrayBuffer memoryBuffer;
                SpawnJSObject? disposeWasmMemory = null;   // track per-dispatch memory for cleanup
                SharedArrayBuffer? disposeBuffer = null;

                if (pipelined)
                {
                    // TryJoinPipeline checked that the cached memory is large enough: no create, no grow.
                    wasmMemory = CachedWasmMemory!;
                    memoryBuffer = CachedMemoryBuffer!;
                }
                else if (!hasConcurrentWork && CachedWasmMemory != null && wasmPages <= CachedWasmPages)
                {
                    // Reuse cached memory — fast path for render loops (same kernel, no overlap)
                    wasmMemory = CachedWasmMemory;
                    memoryBuffer = CachedMemoryBuffer!;
                    if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm-MEM-REUSE] disp={dispNum} need={wasmPages} cached={CachedWasmPages} cap={_maxLinearMemoryPages}");
                }
                else if (!hasConcurrentWork)
                {
                    // No concurrent work, but need bigger (or first) memory.
                    // GROW existing memory instead of creating new — avoids browser
                    // SharedArrayBuffer allocation limits that cause OOM when many
                    // Wasm modules are compiled (e.g., RadixSort pairs pipeline).
                    if (CachedWasmMemory == null)
                    {
                        // DIAGNOSTIC (Tuvok 2026-05-26, RETAINED default-off): PreGrowPages lets a
                        // run pre-reserve a large initial memory so NO dispatch ever needs
                        // memory.grow — the "remove the suspected cause" test of the SAB-growth-lag
                        // hypothesis (disfavored but not killed). No-op (0) in production.
                        int initialPages = Math.Min(_maxLinearMemoryPages,
                            Math.Max(wasmPages, WasmBackend.PreGrowPages));
                        CachedWasmPages = initialPages;
                        CachedWasmMemory = js.Call<string, SpawnJSObject>(
                            "eval",
                            $"new WebAssembly.Memory({{ initial: {initialPages}, maximum: {_maxLinearMemoryPages}, shared: true }})");
                        CachedMemoryBuffer = CachedWasmMemory.JSRef!.Get<SharedArrayBuffer>("buffer");
                        CachedWasmMemoryId = Interlocked.Increment(ref s_nextWasmMemoryId);
                        if (UsesSharedMemory) SharedEntry.CreateCount++;
                        _initializedWorkersByKernel.Clear();
                        if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm-MEM-INIT] disp={dispNum} pages={initialPages} (need={wasmPages}) bytes={initialPages * 65536} cap={_maxLinearMemoryPages} shared={UsesSharedMemory}");
                    }
                    else
                    {
                        // Grow in place — SharedArrayBuffer stays valid, workers see growth
                        int growBy = wasmPages - CachedWasmPages;
                        if (growBy > 0)
                        {
                            if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm-MEM-GROW] disp={dispNum} from={CachedWasmPages} to={wasmPages} growBy={growBy} cap={_maxLinearMemoryPages}");
                            int growResult = CachedWasmMemory.JSRef!.Call<int, int>("grow", growBy); s_memoryGrows++;
                            if (growResult == -1)
                                throw new OutOfMemoryException($"WebAssembly.Memory.grow({growBy} pages) failed. Current: {CachedWasmPages} pages, requested: {wasmPages} pages ({wasmPages * 64}KB), cap: {_maxLinearMemoryPages} pages ({_maxLinearMemoryPages * 64}KB)");
                            CachedWasmPages = wasmPages;
                            // Re-get buffer reference (same SAB but .buffer accessor may update)
                            CachedMemoryBuffer?.Dispose();
                            CachedMemoryBuffer = CachedWasmMemory.JSRef!.Get<SharedArrayBuffer>("buffer");
                            // a grow keeps the memory (and its id): the workers' modules and instances stay valid. Clearing the kernel table here made every worker
                            // compile every kernel again after each grow, under new kernel ids (which also reset the measured costs of WorkersFor) (2026-12-18).
                        }
                    }
                    wasmMemory = CachedWasmMemory!;
                    memoryBuffer = CachedMemoryBuffer!;
                }
                else
                {
                    // "Concurrent" dispatches — on Blazor WASM (single-threaded), these
                    // are actually serialized via _pendingWork. They appear concurrent because
                    // _activeDispatchCount is incremented before the async task starts.
                    // Reuse cached memory instead of creating new — avoids OOM from
                    // repeated SharedArrayBuffer allocation (the root cause of pairs sort OOM).
                    if (CachedWasmMemory == null)
                    {
                        // DIAGNOSTIC (Tuvok 2026-05-26): see PreGrowPages note in the
                        // non-concurrent branch above. No-op (0) in production.
                        int initialPages = Math.Min(_maxLinearMemoryPages,
                            Math.Max(wasmPages, WasmBackend.PreGrowPages));
                        CachedWasmPages = initialPages;
                        CachedWasmMemory = js.Call<string, SpawnJSObject>(
                            "eval",
                            $"new WebAssembly.Memory({{ initial: {initialPages}, maximum: {_maxLinearMemoryPages}, shared: true }})");
                        CachedMemoryBuffer = CachedWasmMemory.JSRef!.Get<SharedArrayBuffer>("buffer");
                        CachedWasmMemoryId = Interlocked.Increment(ref s_nextWasmMemoryId);
                        if (UsesSharedMemory) SharedEntry.CreateCount++;
                        _initializedWorkersByKernel.Clear();
                        if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm-MEM-INIT-CC] disp={dispNum} pages={initialPages} (need={wasmPages}) bytes={initialPages * 65536} cap={_maxLinearMemoryPages} shared={UsesSharedMemory}");
                    }
                    else if (wasmPages > CachedWasmPages)
                    {
                        int growBy = wasmPages - CachedWasmPages;
                        if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm-MEM-GROW-CC] disp={dispNum} from={CachedWasmPages} to={wasmPages} growBy={growBy} cap={_maxLinearMemoryPages}");
                        int growResult = CachedWasmMemory.JSRef!.Call<int, int>("grow", growBy); s_memoryGrows++;
                        if (growResult == -1)
                            throw new OutOfMemoryException($"WebAssembly.Memory.grow({growBy} pages) failed. Current: {CachedWasmPages} pages, requested: {wasmPages} pages ({wasmPages * 64}KB), cap: {_maxLinearMemoryPages} pages ({_maxLinearMemoryPages * 64}KB)");
                        CachedWasmPages = wasmPages;
                        CachedMemoryBuffer?.Dispose();
                        CachedMemoryBuffer = CachedWasmMemory.JSRef!.Get<SharedArrayBuffer>("buffer");
                        // a grow keeps the memory (and its id): the workers' modules and instances stay valid. Clearing the kernel table here made every worker
                        // compile every kernel again after each grow, under new kernel ids (which also reset the measured costs of WorkersFor) (2026-12-18).
                    }
                    wasmMemory = CachedWasmMemory!;
                    memoryBuffer = CachedMemoryBuffer!;
                }

                // Each buffer's range in the linear memory: (source offset in the buffer, memory offset, length).
                var memRanges = new (int Source, int Offset, int Length)[bufferInfos.Count];
                var memBuffers = new WasmMemoryBuffer[bufferInfos.Count];
                for (int i = 0; i < bufferInfos.Count; i++)
                {
                    var (rMin, rMax) = bufferRanges[i];
                    if (rMin == int.MaxValue) { rMin = 0; rMax = (int)bufferInfos[i].buffer.LengthInBytes; }
                    memBuffers[i] = bufferInfos[i].buffer;
                    memRanges[i] = (rMin, bufferOffsets[i], rMax - rMin);
                }

                // Serialized path: ranges a previous dispatch left in place at the same offsets are not copied in
                // again (WasmResidency); every other held range is written back to its buffer first.
                bool[]? inPlace = null;
                if (!pipelined)
                {
                    if (EnableBufferResidency)
                    {
                        HashSet<int>? fromSnapshot = null;
                        if (argDispatchIntents != null)
                            for (int i = 0; i < memBuffers.Length; i++)
                                if (argDispatchIntents.TryGetValue(memBuffers[i], out var q)
                                    && memBuffers[i].GetSnapshotForDispatch(q) != null)
                                    (fromSnapshot ??= new HashSet<int>()).Add(i);
                        // homes: under the gate now, so evictions (write-backs) cannot meet another dispatch in this memory
                        long profCommit = WasmDispatchProfile.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                        if (residentLayout) Residency.Commit(homeBuffers!, homeOffsets!, homeMask!);
                        else if (Residency.HomeCount > 0) // a packed layout overlaps them
                            Residency.DropHomes($"packed layout (homes dropped: {packedWhy ?? "homes off"}{(pipelineCandidate ? ", then not pipelined" : "")})");
                        if (WasmDispatchProfile.Enabled) profCommit = WasmDispatchProfile.Add(ref WasmDispatchProfile.CommitTicks, profCommit);
                        inPlace = Residency.BeginDispatch(memBuffers, memRanges, fromSnapshot, keepOthers: residentLayout, writesFrom: buffersEnd, writesTo: totalWithBarriers);
                        if (WasmDispatchProfile.Enabled) WasmDispatchProfile.Add(ref WasmDispatchProfile.BeginTicks, profCommit);
                    }
                    else
                        Residency.FlushAll(drop: true, "dispatch not kept in place");
                }

                // Zero the dispatch region, except the buffer ranges: a range is either still in place or about
                // to be overwritten by its copy-in, and zeroing it first was a third pass over every argument
                // buffer per dispatch. Everything else (gaps, scratch, struct, shared, barrier regions) is zeroed
                // as before: a kernel reading where nothing was copied must not see a previous dispatch's bytes.
                int zeroEnd = totalWithBarriers;
                if (residentLayout && !pipelined)
                {
                    // below buffersEnd lie the homes of other buffers, still current: only this dispatch's own regions are zeroed
                    if (zeroEnd > buffersEnd)
                    {
                        using var own = new Uint8Array(memoryBuffer, buffersEnd, zeroEnd - buffersEnd);
                        own.JSRef!.CallVoid("fill", 0);
                    }
                }
                else if (zeroEnd > 0 && !pipelined) // a pipelined dispatch zeroes in the worker
                {
                    int from = 0;
                    foreach (var r in memRanges.OrderBy(r => r.Offset))
                    {
                        if (r.Length <= 0) continue;
                        if (r.Offset > from)
                        {
                            using var gap = new Uint8Array(memoryBuffer, from, Math.Min(r.Offset, zeroEnd) - from);
                            gap.JSRef!.CallVoid("fill", 0);
                        }
                        from = Math.Max(from, r.Offset + r.Length);
                        if (from >= zeroEnd) break;
                    }
                    if (from < zeroEnd)
                    {
                        using var rest = new Uint8Array(memoryBuffer, from, zeroEnd - from);
                        rest.JSRef!.CallVoid("fill", 0);
                    }
                }

                // Copy buffer data into the Wasm linear memory at computed offsets.
                // Only the used SubView range is copied (not the full parent buffer).
                // Also snapshot each buffer's `HostWriteCounter` — the copy-OUT
                // phase will compare against the same counter post-dispatch and
                // skip copy-OUT if the counter changed (host wrote to SharedBuffer
                // during the dispatch — preserve that write, don't clobber).
                if (hostWriteSnapshot.Length < bufferInfos.Count)
                    hostWriteSnapshot = new int[bufferInfos.Count];
                // Track per-bufferIndex whether copy-IN read from a queue-time
                // snapshot (vs direct SharedBuffer). copy-OUT below uses this to
                // skip writing back stale snapshot data for inputs whose
                // SharedBuffer has been overwritten by a host write since queue.
                var bufIndicesReadFromSnapshot = new HashSet<int>();
                long profCopyIn = WasmDispatchProfile.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                // A pipelined dispatch copies in (and out) inside the worker, at its turn in the queue:
                // record each used range instead. The ranges are the same ones the loop below copies.
                WasmMemoryBuffer[]? pipeBuffers = null;
                int[]? pipeRanges = null;
                if (pipelined)
                {
                    pipeBuffers = new WasmMemoryBuffer[bufferInfos.Count];
                    pipeRanges = new int[bufferInfos.Count * 3];
                    for (int i = 0; i < bufferInfos.Count; i++)
                    {
                        var (buf, _) = bufferInfos[i];
                        var (rangeMin, rangeMax) = bufferRanges[i];
                        if (rangeMin == int.MaxValue) { rangeMin = 0; rangeMax = (int)buf.LengthInBytes; }
                        pipeBuffers[i] = buf;
                        pipeRanges[i * 3] = rangeMin;
                        pipeRanges[i * 3 + 1] = bufferOffsets[i];
                        pipeRanges[i * 3 + 2] = rangeMax - rangeMin;
                    }
                }
                for (int i = 0; !pipelined && i < bufferInfos.Count; i++)
                {
                    var (buf, _) = bufferInfos[i];
                    int offset = bufferOffsets[i];
                    var (rangeMin, rangeMax) = bufferRanges[i];
                    if (rangeMin == int.MaxValue) { rangeMin = 0; rangeMax = (int)buf.LengthInBytes; }
                    int rangeSize = rangeMax - rangeMin;
                    if (inPlace != null && inPlace[i])
                    {
                        // still in place from the previous dispatch (its bytes are newer than SharedBuffer's)
                        hostWriteSnapshot[i] = buf.HostWriteCounter;
                        continue;
                    }

                    // Read from the lazy-materialized snapshot iff a host write fired
                    // between this dispatch's queue time and now (i.e. the buffer's
                    // HostWriteCounter has advanced past the queue-time value AND a
                    // pinned snapshot exists). Otherwise read SharedBuffer directly,
                    // which by here carries every prior dispatch's copy-OUT data
                    // (correct for in-place multi-pass kernels like RadixSort).
                    // Falls back to SharedBuffer for buffers that weren't in args at
                    // queue time (e.g. struct-with-view fields discovered during the
                    // dispatcher's own iav extraction below).
                    SharedArrayBuffer srcSab = buf.RawSharedBuffer;
                    if (argDispatchIntents != null
                        && argDispatchIntents.TryGetValue(buf, out var qhwc))
                    {
                        var pinned = buf.GetSnapshotForDispatch(qhwc);
                        if (pinned != null)
                        {
                            srcSab = pinned;
                            bufIndicesReadFromSnapshot.Add(i);
                        }
                    }

                    using var srcView = new Uint8Array(srcSab, rangeMin, rangeSize);
                    using var dstView = new Uint8Array(memoryBuffer, offset, rangeSize);
                    dstView.JSRef!.CallVoid("set", srcView);
                    if (WasmDispatchProfile.Enabled) WasmDispatchProfile.CopyInBytes += rangeSize;
                    if (buf.HomeOwner != null)
                    {
                        s_homedCopyIns++;
                        var why = buf.ResidencyLostWhy ?? "never held";
                        lock (s_homedCopyInWhy) s_homedCopyInWhy[why] = s_homedCopyInWhy.GetValueOrDefault(why) + 1;
                    }
                    hostWriteSnapshot[i] = buf.HostWriteCounter;
                }
                if (WasmDispatchProfile.Enabled) WasmDispatchProfile.Add(ref WasmDispatchProfile.CopyInTicks, profCopyIn);
                // Debug: check buf.SharedBuffer and Wasm memory after copy-in.
                // Gate the entire block behind VerboseLogging — the JS interop calls allocate
                // typed array views per dispatch even when the log message is suppressed, and
                // the hardcoded `length=4` throws RangeError for sub-word buffers (1-element
                // short = 2 bytes < 4). Surfaced 2026-05-04 by Tests23_MinimalShortIntBodyStruct
                // on Wasm.
                if (WasmBackend.VerboseLogging
                    && !pipelined
                    && dispNum >= 1 && dispNum <= 8
                    && bufferInfos.Count > 0)
                {
                    int sabLen = (int)Math.Min(4, bufferInfos[0].buffer.LengthInBytes);
                    int wmLen = (int)Math.Min(4, bufferInfos[0].buffer.LengthInBytes);
                    if (sabLen >= 4 && wmLen >= 4)
                    {
                        // What's in the buffer's SharedArrayBuffer?
                        using var sabView = new Uint8Array(bufferInfos[0].buffer.RawSharedBuffer, 0, sabLen);
                        int sabVal = BitConverter.ToInt32(sabView.ReadBytes());
                        // What's in Wasm memory after copy-in?
                        using var wmView = new Uint8Array(memoryBuffer, bufferOffsets[0], wmLen);
                        int wmVal = BitConverter.ToInt32(wmView.ReadBytes());
                        _dispatchLog += $"|D{dispNum}pre:sab={sabVal},wm={wmVal}";
                    }
                }
                _lastImplicitIndexDebug += $" | bufInfoCnt={bufferInfos.Count} bufOffCnt={bufferOffsets.Count}";
                // CRITICAL: Set each buffer's NativePtr to its Wasm memory offset.
                // When struct parameters contain ArrayViews, the struct serialization
                // (Unsafe.Write) copies the NativePtr value into the byte array. The
                // kernel reads this as the buffer's address. With NativePtr=0, the kernel
                // would write to address 0 instead of the buffer's actual Wasm position.
                // We restore NativePtr to 0 after serialization.
                // NOTE: NativePtr points to where the buffer's START (byte 0) would be in
                // Wasm memory. Since we only copy the used range starting at rangeMin,
                // we subtract rangeMin so SubView offsets resolve correctly:
                //   wasmAddr = NativePtr + subViewByteOffset
                //            = (bufferOffset - rangeMin) + subViewByteOffset
                for (int i = 0; i < bufferInfos.Count; i++)
                {
                    var (buf, _) = bufferInfos[i];
                    var (rangeMin, _) = bufferRanges[i];
                    if (rangeMin == int.MaxValue) rangeMin = 0;
                    buf.NativePtr = (IntPtr)(bufferOffsets[i] - rangeMin);
                }

                // Build flat argument list
                // Track struct scalar args that need to be written into scratch memory
                var structScratchWrites = new List<(int scratchOffset, byte[] bytes)>();
                int scratchCursor = 0; // offset within scratch region

                // OOB diagnostic: view layout summary for error messages. Built only if an error message
                // asks for it (ToString) - formatting it on every dispatch was pure overhead.
                int memorySize = wasmPages * 65536;
                _lastViewLayoutDiag = new ViewLayoutDiag(wasmArgs, viewBufferIdx, bufferRanges, bufferOffsets,
                    viewSubOffsets, viewElemSizes, memorySize);

                long profFlat = WasmDispatchProfile.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                var flatArgs = new List<string>();
                int viewIndex = 0; // tracks views for SubView offset lookup
                int wasmArgIdx = 0; // tracks current wasmArgs index for IR param lookup
                int structSerializeIdx = 0;
                foreach (var (isBuffer, buffer, length, stride, stride2, value, extents) in wasmArgs)
                {
                    if (isBuffer)
                    {
                        // Compute the kernel's byte address for this view:
                        // = buffer's Wasm memory base + (SubView byte offset - rangeMin)
                        // Since only the used range [rangeMin, rangeMax) was copied to Wasm
                        // memory, we subtract rangeMin to get the offset within the copied region.
                        int bufIdx = viewBufferIdx[viewIndex];
                        var (rMin, _) = bufferRanges[bufIdx];
                        if (rMin == int.MaxValue) rMin = 0;
                        int viewOffset = bufferOffsets[bufIdx] + viewSubOffsets[viewIndex] - rMin;
                        flatArgs.Add(viewOffset.ToString());
                        flatArgs.Add(length.ToString());
                        if (stride != -1) // -1 = skip (struct-embedded views)
                            flatArgs.Add(stride.ToString());
                        if (stride2 != -1)
                            flatArgs.Add(stride2.ToString());
                        if (extents != null)
                            foreach (var e in extents) flatArgs.Add(e.ToString(System.Globalization.CultureInfo.InvariantCulture));
                        viewIndex++;
                    }
                    else
                    {
                        // INVARIANT culture is REQUIRED: flatArgs are spliced into the worker script
                        // as JS call-expression tokens (kernel(..., <arg>)). The current culture's ICU
                        // number format breaks the generated JS two ways: (1) ±inf/NaN format as the
                        // Unicode "-∞"/"∞"/"NaN" symbols (".NET 5+ en-US uses "∞") → "Invalid or
                        // unexpected token"; invariant gives the JS-valid globals "-Infinity"/"Infinity"/
                        // "NaN". (2) decimal-comma cultures format "3,14" → a broken 2-arg list. Invariant
                        // yields a JS-parseable token for every finite + special float/double.
                        if (value is float fv) flatArgs.Add(fv.ToString("G9", System.Globalization.CultureInfo.InvariantCulture));
                        else if (value is double dv) flatArgs.Add(dv.ToString("G17", System.Globalization.CultureInfo.InvariantCulture));
                        // Half/bf16 by-value SCALAR params: they compute as f32 in the kernel (the f32
                        // register/local model), so pass the WIDENED f32 value - not the 2-byte struct.
                        // Without this, a Half/bf16 scalar (a value-type struct) fell into the struct-
                        // serialize-to-scratch branch below and the kernel read its raw 16 bits as the
                        // value (got 38656 instead of ~0). Lossless: f16/bf16 are exact f32 subsets.
                        else if (value is global::ILGPU.Half hv16)
                            flatArgs.Add(((float)hv16).ToString("G9", System.Globalization.CultureInfo.InvariantCulture));
                        else if (value is global::ILGPU.BFloat16 bf16v)
                            flatArgs.Add(((float)bf16v).ToString("G9", System.Globalization.CultureInfo.InvariantCulture));
                        // FP8 (Float8E4M3/E5M2) + FP4 (Float4E2M1) by-value SCALAR params: same f32-register
                        // model as Half/bf16 - they compute as f32 in the kernel (the scalar param local is
                        // an f32, GetWasmType -> F32), so pass the WIDENED f32 value, not the 1-byte struct.
                        // Without this the struct falls into the struct-serialize branch and the kernel reads
                        // its raw bits as the value. (Lossless: every FP8/FP4 code is an exact f32.)
                        else if (value is global::ILGPU.Float8E4M3 fp8a)
                            flatArgs.Add(((float)fp8a).ToString("G9", System.Globalization.CultureInfo.InvariantCulture));
                        else if (value is global::ILGPU.Float8E5M2 fp8b)
                            flatArgs.Add(((float)fp8b).ToString("G9", System.Globalization.CultureInfo.InvariantCulture));
                        else if (value is global::ILGPU.Float4E2M1 fp4v)
                            flatArgs.Add(((float)fp4v).ToString("G9", System.Globalization.CultureInfo.InvariantCulture));
                        else if (value is long lv) flatArgs.Add($"{lv}n"); // BigInt for i64
                        else if (value is ulong ulv) flatArgs.Add($"{ulv}n"); // BigInt for i64
                        else if (value != null && !value.GetType().IsPrimitive && !value.GetType().IsEnum
                            && (value.GetType().IsValueType
                                || value.GetType().IsDefined(typeof(System.Runtime.CompilerServices.CompilerGeneratedAttribute), false)))
                        {
                            // Check if the IR treats this as a scalar (e.g., SpecializedValue<int>
                            // is a struct wrapping an int, but the IR lowers it to PrimitiveType).
                            // In that case, unwrap to the inner value instead of serializing to scratch.
                            int irIdx = structSerializeIdx < wasmStructIrParamIndices.Count
                                ? wasmStructIrParamIndices[structSerializeIdx]
                                : structSerializeIdx + compiledKernel.IrUserParamIndexOffset;
                            structSerializeIdx++;
                            WasmParamInfo? irParam = null;
                            foreach (var pi in paramInfos)
                            {
                                if (pi.Index == irIdx)
                                {
                                    irParam = pi;
                                    break;
                                }
                            }
                            if (irParam != null && irParam.IsScalar && irParam.StructFields == null && irParam.StructSize == 0)
                            {
                                // IR expects a scalar, but CLR has a wrapper struct. Extract first field.
                                var innerFields = value.GetType().GetFields(
                                    BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
                                object innerVal = value;
                                // Unwrap nested wrappers until we get a primitive
                                while (innerFields.Length > 0 && !innerVal.GetType().IsPrimitive)
                                {
                                    innerVal = innerFields[0].GetValue(innerVal);
                                    if (innerVal == null) break;
                                    innerFields = innerVal.GetType().GetFields(
                                        BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
                                }
                                if (innerVal != null && innerVal.GetType().IsPrimitive)
                                {
                                    if (innerVal is float fvi) flatArgs.Add(fvi.ToString("G9", System.Globalization.CultureInfo.InvariantCulture));
                                    else if (innerVal is double dvi) flatArgs.Add(dvi.ToString("G17", System.Globalization.CultureInfo.InvariantCulture));
                                    else if (innerVal is long lvi) flatArgs.Add($"{lvi}n");
                                    else if (innerVal is ulong ulvi) flatArgs.Add($"{ulvi}n");
                                    else flatArgs.Add(WasmScalarToken(innerVal));
                                    wasmArgIdx++;
                                    continue;
                                }
                            }

                            // Look up the IR struct layout from the compiled kernel's param info.
                            // This tells us the exact byte offset and type of each leaf field
                            // as the kernel expects them in scratch memory.
                            int irParamIdx = irIdx;
                            var irLayout = irParam?.StructFields;
                            int irStructSize = irParam?.StructSize ?? 0;
                            var piEntry = irParam;
                            _lastImplicitIndexDebug += $" | STRUCT: idx={wasmArgIdx},irIdx={irParamIdx},piCnt={paramInfos.Count},hasLayout={irLayout != null},irSize={irStructSize},piIsView={piEntry?.IsView},piIsScalar={piEntry?.IsScalar},piName={piEntry?.Name},irType={piEntry?.IRTypeName}";

                            byte[] bytes;
                            int structSize;
                            if (irLayout != null && irLayout.Count > 0 && irStructSize > 0)
                            {
                                // Manual serialization using IR layout.
                                structSize = irStructSize;
                                bytes = new byte[structSize];
                                bool isDisplayClass = !value.GetType().IsValueType
                                    && value.GetType().IsDefined(typeof(System.Runtime.CompilerServices.CompilerGeneratedAttribute), false);

                                if (isDisplayClass)
                                {
                                    // Capturing-lambda display class (reference type): cannot
                                    // Unsafe.Write or SizeOf the CLR type. Walk capture fields in
                                    // declaration order and pack into IR layout (matches WebGL path).
                                    var captFields = value.GetType().GetFields(
                                        BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
                                    int captIdx = 0;
                                    for (int fi = 0; fi < irLayout.Count; fi++)
                                    {
                                        var field = irLayout[fi];
                                        if (field.IsViewPtr)
                                            continue;
                                        object? fieldVal = captIdx < captFields.Length
                                            ? captFields[captIdx++].GetValue(value)
                                            : null;
                                        WritePrimitiveToBytes(bytes, field.Offset, fieldVal, field.WasmType, field.Size);
                                    }
                                    _lastImplicitIndexDebug += $" | DisplayClass: fields={captFields.Length}, irLeaves={irLayout.Count}";
                                }
                                else
                                {
                                int clrStructSize = global::ILGPU.Interop.SizeOf(value.GetType());
                                _lastImplicitIndexDebug += $" | IRLayout: fields={irLayout.Count}, size={structSize}, clrSize={clrStructSize}";

                                // Cross-assembly body structs (e.g. SpawnDev.ILGPU.ML.Tensors.TensorView<T>)
                                // share the same CLR sequential layout as same-assembly mirrors, but
                                // CLR flatten order can diverge from IR leaf order. When sizes match,
                                // blit the CLR struct verbatim then patch only the view-pointer slots.
                                if (clrStructSize == irStructSize)
                                {
                                    var handle = System.Runtime.InteropServices.GCHandle.Alloc(
                                        bytes, System.Runtime.InteropServices.GCHandleType.Pinned);
                                    try
                                    {
                                        unsafe
                                        {
                                            byte* ptr = (byte*)handle.AddrOfPinnedObject();
                                            var unsafeWriteMethod = _unsafeWriteCache.GetOrAdd(value.GetType(), t =>
                                                typeof(Unsafe)
                                                    .GetMethod("Write", BindingFlags.Public | BindingFlags.Static)!
                                                    .MakeGenericMethod(t));
                                            unsafeWriteMethod.Invoke(null, new object[] { (IntPtr)ptr, value });
                                        }
                                    }
                                    finally { handle.Free(); }

                                    var viewsInStruct = new List<IArrayView>();
                                    CollectArrayViewsFromStruct(value, viewsInStruct);
                                    int viewPatchIdx = 0;
                                    for (int fi = 0; fi < irLayout.Count; fi++)
                                    {
                                        var field = irLayout[fi];
                                        if (!field.IsViewPtr)
                                            continue;

                                        IArrayView? iavInner = viewPatchIdx < viewsInStruct.Count
                                            ? viewsInStruct[viewPatchIdx++]
                                            : null;
                                        WriteViewPtrToStructBytes(
                                            bytes, field.Offset, field.Size, iavInner,
                                            uniqueBuffers, bufferOffsets);
                                    }
                                }
                                else
                                {
                                    var flatValues = new List<object>();
                                    FlattenCLRStruct(value, flatValues);

                                    _lastImplicitIndexDebug += $" | clrFlat={flatValues.Count}";

                                    // When CLR flatten count matches IR leaf count, write field-by-field
                                    // in lockstep. The view/non-view split path mis-orders cross-assembly
                                    // TensorView<T> (clrSize 64, irSize 48, flatCount 8) — surfaced by
                                    // ML_TensorView_Half_RoundTrip_CrossAssembly (2026-05-28).
                                    if (flatValues.Count == irLayout.Count)
                                    {
                                        var viewsInStruct = new List<IArrayView>();
                                        CollectArrayViewsFromStruct(value, viewsInStruct);
                                        int viewPatchIdx = 0;
                                        for (int fi = 0; fi < irLayout.Count; fi++)
                                        {
                                            var field = irLayout[fi];
                                            object? fieldVal = field.IsViewPtr
                                                ? (viewPatchIdx < viewsInStruct.Count ? viewsInStruct[viewPatchIdx++] : null)
                                                : flatValues[fi];
                                            _lastImplicitIndexDebug += $" | f{fi}:off={field.Offset},t=0x{field.WasmType:X2},vp={field.IsViewPtr},v={fieldVal?.GetType().Name}";

                                            if (field.IsViewPtr)
                                            {
                                                WriteViewPtrToStructBytes(
                                                    bytes, field.Offset, field.Size, fieldVal as IArrayView,
                                                    uniqueBuffers, bufferOffsets);
                                            }
                                            else
                                            {
                                                WritePrimitiveToBytes(bytes, field.Offset, fieldVal, field.WasmType, field.Size);
                                            }
                                        }
                                    }
                                    else
                                    {
                                        var viewValues = flatValues.Where(v => v is IArrayView).ToList();
                                        var nonViewValues = flatValues.Where(v => !(v is IArrayView)).ToList();
                                        int viewIdx = 0, nonViewIdx = 0;
                                        for (int fi = 0; fi < irLayout.Count; fi++)
                                        {
                                            var field = irLayout[fi];
                                            object? fieldVal;
                                            if (field.IsViewPtr && viewIdx < viewValues.Count)
                                                fieldVal = viewValues[viewIdx++];
                                            else if (!field.IsViewPtr && nonViewIdx < nonViewValues.Count)
                                                fieldVal = nonViewValues[nonViewIdx++];
                                            else
                                                fieldVal = null;
                                            _lastImplicitIndexDebug += $" | f{fi}:off={field.Offset},t=0x{field.WasmType:X2},vp={field.IsViewPtr},v={fieldVal?.GetType().Name}";

                                            if (field.IsViewPtr)
                                            {
                                                WriteViewPtrToStructBytes(
                                                    bytes, field.Offset, field.Size, fieldVal as IArrayView,
                                                    uniqueBuffers, bufferOffsets);
                                            }
                                            else
                                            {
                                                WritePrimitiveToBytes(bytes, field.Offset, fieldVal, field.WasmType, field.Size);
                                            }
                                        }
                                    }
                                }
                                }
                                // TEMP: store view pointer debug info
                                {
                                    var vpDbg = new System.Text.StringBuilder();
                                    for (int dfi = 0; dfi < irLayout.Count; dfi++)
                                    {
                                        var df = irLayout[dfi];
                                        int val = df.Size >= 4 ? BitConverter.ToInt32(bytes, df.Offset) : bytes[df.Offset];
                                        vpDbg.Append($"[{dfi}]off={df.Offset},t={df.WasmType:X},vp={df.IsViewPtr},sz={df.Size},val={val} ");
                                    }
                                    _lastStructSerialDebug = (_lastStructSerialDebug ?? "") + $" | param{wasmArgIdx}@{structRegionBase + scratchCursor}:{vpDbg}";
                                }
                            }
                            else if (value.GetType().IsValueType)
                            {
                                // Fallback: use Unsafe.Write (works for any value-type struct
                                // including those with class-reference fields via the GC heap).
                                // The previous Marshal.StructureToPtr branch (for non-generic
                                // value types) failed with `MarshalDirectiveException: Type
                                // ILGPU.Util.DisposeBase ... must have a StructLayout attribute`
                                // when the struct contained ArrayView<T> fields — ArrayView<T>
                                // has a `Buffer` reference field of type MemoryBuffer (which
                                // derives from DisposeBase, no StructLayout). User-authored
                                // body structs (Tests23_RegisterHeavyBody with 12 ArrayView<int>
                                // fields) trip this path because their IR struct layout was
                                // either not populated or not picked up at the IR-aware path
                                // above. Unsafe.Write is layout-agnostic and works in both
                                // generic and non-generic cases — switching unconditionally
                                // closes the marshaling crash without losing correctness for
                                // the kernel-side bytes (which are then over-written with the
                                // proper IR layout below by the existing struct-to-scratch
                                // serialization path that uses NativePtr for view-pointer
                                // patching). (rc.16 RegisterHeavyBody marshaling fix, 2026-05-05.)
                                structSize = global::ILGPU.Interop.SizeOf(value.GetType());
                                bytes = new byte[structSize];
                                var handle = System.Runtime.InteropServices.GCHandle.Alloc(bytes, System.Runtime.InteropServices.GCHandleType.Pinned);
                                try
                                {
                                    unsafe
                                    {
                                        byte* ptr = (byte*)handle.AddrOfPinnedObject();
                                        var unsafeWriteMethod = _unsafeWriteCache.GetOrAdd(value.GetType(), t =>
                                            typeof(Unsafe)
                                                .GetMethod("Write", BindingFlags.Public | BindingFlags.Static)!
                                                .MakeGenericMethod(t));
                                        unsafeWriteMethod.Invoke(null, new object[] { (IntPtr)ptr, value });
                                    }
                                }
                                finally { handle.Free(); }
                            }
                            else
                            {
                                // Reference type (display class): flatten
                                // fields via reflection and serialize each
                                // primitive to scratch.
                                var captureValues = new List<object>();
                                FlattenCLRStruct(value, captureValues);
                                structSize = 0;
                                foreach (var cv in captureValues)
                                {
                                    if (cv is long || cv is double) structSize += 8;
                                    else structSize += 4;
                                }
                                bytes = new byte[structSize];
                                int off = 0;
                                foreach (var cv in captureValues)
                                {
                                    WritePrimitiveToBytes(bytes, off, cv,
                                        0x7F /* i32 default */, 4);
                                    if (cv is long || cv is double) off += 8;
                                    else off += 4;
                                }
                            }

                            // Align to 4 bytes within the struct region (AFTER per-thread scratch).
                            // Using structRegionBase instead of scratchBase prevents overlap
                            // with thread 0's scratch where state is saved during barrier yields.
                            scratchCursor = (scratchCursor + 3) & ~3;
                            int absoluteOffset = structRegionBase + scratchCursor;
                            structScratchWrites.Add((absoluteOffset, bytes));
                            flatArgs.Add(absoluteOffset.ToString());
                            scratchCursor += structSize;
                            if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm] Struct scalar arg: type={value.GetType().Name}, size={structSize}, scratchOffset={absoluteOffset}, structRegionBase={structRegionBase}");
                        }
                        else flatArgs.Add(WasmScalarToken(value));
                    }
                    wasmArgIdx++;
                }

                // Write struct scalar args into scratch memory region (a pipelined dispatch hands them to
                // the worker, which writes them after its copy-in).
                byte[]? pipeStructBytes = null;
                int[]? pipeStructOffsets = null;
                if (pipelined && structScratchWrites.Count > 0)
                {
                    int totalStructWriteBytes = 0;
                    foreach (var (_, bytes) in structScratchWrites) totalStructWriteBytes += bytes.Length;
                    pipeStructBytes = new byte[totalStructWriteBytes];
                    pipeStructOffsets = new int[structScratchWrites.Count * 2];
                    int cursor = 0;
                    for (int si = 0; si < structScratchWrites.Count; si++)
                    {
                        var (scratchOffset, bytes) = structScratchWrites[si];
                        System.Buffer.BlockCopy(bytes, 0, pipeStructBytes, cursor, bytes.Length);
                        pipeStructOffsets[si * 2] = scratchOffset;
                        pipeStructOffsets[si * 2 + 1] = bytes.Length;
                        cursor += bytes.Length;
                    }
                }
                else if (structScratchWrites.Count > 0)
                {
                    foreach (var (scratchOffset, bytes) in structScratchWrites)
                    {
                        using var dstView = new Uint8Array(memoryBuffer, scratchOffset, bytes.Length);
                        dstView.JSRef!.CallVoid("set", (object)bytes);
                    }
                }

                if (profFlat != 0) WasmDispatchProfile.Add(ref WasmDispatchProfile.FlatTicks, profFlat);
                // Restore NativePtr to 0 (cleanup from the pre-serialization patching)
                for (int i = 0; i < bufferInfos.Count; i++)
                    bufferInfos[i].buffer.NativePtr = IntPtr.Zero;

                // Log first few dispatches' flat args for debugging
                if (dispNum >= 1 && dispNum <= 6)
                {
                    string flatArgStr = "";
                    for (int fi = 0; fi < flatArgs.Count; fi++)
                        flatArgStr += (fi > 0 ? "," : "") + flatArgs[fi];
                    if (WasmBackend.VerboseLogging) _dispatchLog += $"|D{dispNum}:items={totalItems},gs={groupSize},ng={numGroups},bar={compiledKernel.HasBarriers},flat=[{flatArgStr}]";
                }

                // Dispatch to workers. `traceFoundAnyBufferWrite` + `writtenBufferIndices`
                // are produced by the codegen Store-target trace and currently used only
                // for the diagnostic string (not gating copy-OUT) — a future iteration
                // will use them once the trace covers every Store-target IR shape.
                bool traceFoundAnyBufferWrite = writtenBufferIndices.Count > 0;
                if (WasmDispatchProfile.Enabled) WasmDispatchProfile.Add(ref WasmDispatchProfile.PrepareTicks, profStart);
                if (pipelined)
                {
                    var done = PostPipelined(
                        compiledKernel, totalItems, gridDimX, gridDimY, scratchBase, groupSize,
                        realGroupDimX, realGroupDimY, flatArgs, wasmMemory, zeroEnd,
                        pipeBuffers!, pipeRanges!, pipeStructBytes, pipeStructOffsets, dispNum, costKey, residentLayout ? buffersEnd : 0);
                    await done;
                    return;
                }
                await DispatchToWorkers(
                    totalItems, gridDimX, gridDimY, scratchBase, scratchPerThread,
                    sharedMemBase, barrierBase, fenceSlot, yieldStateRegionBase, compiledKernel,
                    groupSize, numGroups, realGroupDimX, realGroupDimY,
                    flatArgs, compiledKernel.WasmBinary,
                    wasmMemory, memoryBuffer, bufferOffsets, bufferInfos, bufferRanges,
                    writtenBufferIndices, traceFoundAnyBufferWrite, hostWriteSnapshot,
                    bufIndicesReadFromSnapshot,
                    dynamicSharedElements, dispNum, costKey, CleanBuffers(readViewBuffers, maybeWrittenBuffers));

                // Clean up per-dispatch memory (only created for concurrent dispatches)
                disposeBuffer?.Dispose();
                disposeWasmMemory?.Dispose();
            }
            catch (Exception ex) when (!waitingForPrior) // the dispatch that failed has logged its error
            {
                if (WasmBackend.VerboseLogging) _dispatchLog += $"|ERR_D{dispNum}:{ex.Message}";
                WasmBackend.Log($"[Wasm] Kernel execution error: {ex}");
                throw;
            }
            finally
            {
                if (WasmDispatchProfile.Enabled && profStart != 0) WasmDispatchProfile.Add(ref WasmDispatchProfile.TotalTicks, profStart);
                // Always decrement active dispatch count
                _activeDispatchCount--;
                // Release the lazy-snapshot intent for every buffer this dispatch
                // registered at queue time. When the last in-flight intent on a
                // buffer completes, the buffer drops its pinned snapshot (if one
                // was materialized) so memory is released eagerly.
                if (argDispatchIntents != null)
                {
                    foreach (var kv in argDispatchIntents)
                        kv.Key.CompleteDispatchIntent(kv.Value);
                }
                // Release this max-group's shared-linear-memory gate (if this dispatch took it) so the
                // next same-max dispatch — this accelerator's or another's — can proceed.
                heldSharedGate?.Release();
            }
        }

        /// <summary>
        /// Installs persistent OnMessage and OnError handlers on a worker the first time we
        /// dispatch to it. The handlers stay installed for the worker's lifetime and read the
        /// current dispatch's TCS + diagnostic context from <see cref="WorkerDispatchState"/>.
        ///
        /// This was Hypothesis #1 in the wait/notify race investigation (2026-04-26). The prior
        /// per-dispatch attach/detach pattern was suspected of triggering V8 deopt that exposed
        /// timing windows in the wait/notify barrier protocol. Empirically, even with the
        /// switch from wait/notify to spin-yield, the persistent-handler refactor remains
        /// load-bearing for `RadixSortRepeatedResortTest`: per-dispatch handler churn over
        /// hundreds of phases triggers enough V8 deopt that the test misses its 120s timeout.
        /// </summary>
        private void EnsurePersistentHandlers(Worker worker)
        {
            if (_workerHandlers.ContainsKey(worker)) return;

            var state = new WorkerDispatchState();
            _workerHandlers[worker] = state;

            state.MsgHandler = new Action<MessageEvent>((msg) =>
            {
                // The MessageEvent SpawnJSObject is created per worker-response by the SpawnDev.SpawnJS
                // callback marshaller and is OWNED by this handler: ActionCallback<T1>.Invoke calls
                // the delegate and does NOT dispose the arg (verified in SpawnDev.SpawnJS/ActionCallback.cs).
                // Without disposing it, every (dispatch x worker) response pins a MessageEvent (and its
                // .data graph) in the V8 JS heap until finalization - which JS-heap growth alone never
                // triggers under a long Wasm dispatch lane -> the late-lane memory-pressure leak. Dispose
                // on EVERY exit path, including the stray-message early return below. WasmDispatchResponse
                // is a plain C# DTO (no JSObjects), so it stays valid after msg is disposed.
                using var _msgScope = msg;
                if (state.Pipeline.Count > 0)
                {
                    long profAnswer = WasmDispatchProfile.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                    // One interop call: +s = every dispatch up to sequence s is done, -s = dispatch s failed
                    // (and everything before it is done).
                    double ack = PipeJs.JSRef!.Call<MessageEvent, double>("ack", msg);
                    string? error = ack < 0 ? PipeJs.JSRef!.Call<MessageEvent, string>("err", msg) : null;
                    if (ack != Math.Floor(ack))
                    {
                        ack = Math.Floor(ack);
                        var costs = PipeJs.JSRef!.Call<double[]>("takeCosts"); // kernel id, items, ms each
                        for (int c = 0; c + 2 < costs.Length; c += 3) LearnCost((int)costs[c], (int)costs[c + 1], costs[c + 2]);
                    }
                    CompletePipelined(worker, state, (long)Math.Abs(ack), error);
                    if (profAnswer != 0)
                    {
                        WasmDispatchProfile.Add(ref WasmDispatchProfile.ResponseTicks, profAnswer);
                        WasmDispatchProfile.PipelinedAnswers++;
                        WasmDispatchProfile.WorkerMs += PipeJs.JSRef!.Call<double>("takeWt");
                    }
                    return;
                }
                var tcs = state.CurrentTcs;
                if (tcs == null) return; // No in-flight dispatch; ignore late or stray message.
                long profHandler = WasmDispatchProfile.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                state.CurrentTcs = null;
                _acquiredWorkers.Remove(worker);
                _activePool?.Return(worker);
                UnregisterTcs(tcs);

                var response = msg.GetData<WasmDispatchResponse>();

                // Capture diagnostic from worker 0 (preserves prior behavior)
                if (state.WorkerIdx == 0 && _dispatchCount <= 6 && response.diag != null && WasmBackend.VerboseLogging)
                {
                    var d0 = response.diag.Length > 0 ? (int?)response.diag[0] : null;
                    var d1 = response.diag.Length > 1 ? (int?)response.diag[1] : null;
                    _dispatchLog += $"|W0mem=[{d0},{d1}]";
                }

                if (!response.done)
                {
                    var errorMsg = response.error ?? "Unknown worker error";
                    tcs.TrySetException(new Exception(
                        $"[Wasm] Worker {state.WorkerIdx} error: {errorMsg} | kernel={state.KernelName} disp={state.DispNum} pages={CachedWasmPages} mem={CachedWasmPages * 65536} barriers={state.HasBarriers} scratch={state.ScratchBase} shared={state.SharedMemBase} fence={state.FenceSlot} gs={state.GroupSize} spt={state.ScratchPerThread} items={state.TotalItems} wc={state.WorkerCount} views={state.ViewLayoutDiag}"));
                    return;
                }
                if (state.Cost is { } cost)
                {
                    cost.Ms += response.kt;
                    if (--cost.Left == 0) LearnCost(cost.KernelId, cost.Items, cost.Ms);
                }
                if (profHandler != 0)
                {
                    WasmDispatchProfile.SerialHandlerTicks += System.Diagnostics.Stopwatch.GetTimestamp() - profHandler;
                    WasmDispatchProfile.SerialAnswers++;
                    WasmDispatchProfile.SerialKernelMs += response.kt;
                }
                tcs.TrySetResult();
            });

            state.ErrHandler = new Action<Event>((err) =>
            {
                // Same ownership rule as MsgHandler: the Event SpawnJSObject is handler-owned and must be
                // disposed on every path (rare - only fires on a worker-level error - but still leaks if not).
                using var _errScope = err;
                if (state.Pipeline.Count > 0)
                {
                    AbortPipeline(new Exception($"[Wasm] Pipeline worker error during kernel execution | kernel={state.Pipeline.Peek().KernelName} disp={state.Pipeline.Peek().DispNum}"));
                    return;
                }
                var tcs = state.CurrentTcs;
                if (tcs == null) return;
                state.CurrentTcs = null;
                _acquiredWorkers.Remove(worker);
                _activePool?.Return(worker);
                UnregisterTcs(tcs);
                tcs.TrySetException(new Exception($"[Wasm] Worker {state.WorkerIdx} error during kernel execution | kernel={state.KernelName} disp={state.DispNum}"));
            });

            worker.OnMessage += state.MsgHandler;
            worker.OnError += state.ErrHandler;
        }

        /// <summary>
        /// Pipelined dispatch (default on). A flat (no barrier) dispatch small enough for one worker
        /// (at most <see cref="NonBarrierMinItemsPerWorker"/> items) is posted to a single PIPELINE worker
        /// without waiting for the dispatches queued ahead of it. The worker runs its messages strictly in
        /// arrival order and does the per-dispatch memory work itself (zero, copy-in, struct arguments,
        /// kernel, copy-out), so the results are the same as the serialized path, but the host prepares
        /// dispatch N+1 while the worker runs dispatch N instead of paying a full round trip per launch.
        /// Everything else (barrier kernels, large grids, a memory grow, an ordered host write or device copy
        /// in the queue) takes the serialized path, which first waits for the pipeline to drain.
        /// Set false to force the serialized path (A/B measurement, red-checks).
        /// </summary>
        public static bool EnablePipelinedDispatch { get; set; } = true;

        /// <summary>
        /// Lay a dispatch out around the large buffers the previous one used, so they stay at their place in the linear memory (default on).
        /// A range is copied in (and the old one out) whenever its place changes, whole buffers at a time; packed in argument order, a chain
        /// a -> b, b -> c moved every buffer at every step: a kernel over 9,000 floats of a 270 MB buffer took 29 ms.
        /// </summary>
        public static bool KeepBuffersInPlace { get; set; } = true;

        /// <summary>
        /// Give buffers that dispatches read again and again (a model's weights) a home in the linear memory, kept across dispatches (default on
        /// since 5.4.91; off in 5.4.88-5.4.90). A buffer finds its bytes still there at its next dispatch, whatever ran in between, unless the
        /// memory needed the room (least recently used homes go first, written back), so it is copied in once. A buffer gets its home after
        /// 4 read-only dispatches in a row; the others are packed past the homes. Pipelines laid out at
        /// homes keep the ranges held there. Supersedes <see cref="KeepBuffersInPlace"/>. The homes take at most half the maximum linear memory.
        /// Measured with it on against off (2026-12-20): SpawnDev.ILGPU.ML's qwen2.5 decode 705-709 -> 641-677 ms a token, Kokoro even;
        /// SpawnDev.Codecs' Wasm jobs equal or faster (FLAC decode 28 -> 17 ms, WebP lossy decode 45 -> 38, AV1+Opus decode 1444 -> 1361).
        /// </summary>
        public static bool KeepBuffersResident { get; set; } = true;

        /// <summary>Homes in this accelerator's linear memory now (diagnostic, for tests).</summary>
        internal int HomeCountForTests => Residency.HomeCount;

        /// <summary>Pages of this accelerator's linear memory now (diagnostic, for tests).</summary>
        internal int LinearMemoryPages => CachedWasmPages;

        private static long s_memoryGrows, s_homedCopyIns;

        /// <summary>Copy-ins of buffers that have a home so far whose last loss matches <paramref name="why"/> (diagnostic, for tests; process-wide).</summary>
        internal static long HomedCopyInsWhere(Func<string, bool> why)
        {
            long n = 0;
            lock (s_homedCopyInWhy) foreach (var kv in s_homedCopyInWhy) if (why(kv.Key)) n += kv.Value;
            return n;
        }
        private static readonly Dictionary<string, long> s_homedCopyInWhy = new();

        /// <summary>
        /// Diagnostic: the state of this accelerator's linear memory and its buffer residency (homes, held ranges found in place, write-backs,
        /// homes evicted, pages, memory grows so far; a grow makes every worker compile each kernel's module again).
        /// </summary>
        public string ResidencyDiagnostic =>
            $"homes {Residency.HomeCount}, hits {WasmResidency.Hits}, write-backs {WasmResidency.WriteBacks}, evictions {WasmResidency.Evictions}, " +
            $"pages {CachedWasmPages} ({(long)CachedWasmPages * 65536 / (1 << 20)} MB), grows {s_memoryGrows}, pipelined {s_pipelinedDispatchCount}, " +
            $"copy-ins of buffers that have a home {s_homedCopyIns}, staged host writes waiting at most {s_stagedBytesQueuedPeak / (1 << 20)} MB, " +
            $"live buffers {WasmMemoryBuffer.LiveBufferCount} ({WasmMemoryBuffer.LiveBufferBytes / (1 << 20)} MB), host-write snapshots {WasmMemoryBuffer.LiveSnapshotBytes / (1 << 20)} MB" + HomedCopyInReasons() + PipelineReasons() + WriteBackReasons();

        private static string WriteBackReasons()
        {
            var list = new List<KeyValuePair<string, (long Count, long Bytes)>>(WasmResidency.WriteBackWhyCounts());
            if (list.Count == 0) return "";
            list.Sort((a, b) => b.Value.Bytes.CompareTo(a.Value.Bytes));
            var parts = new List<string>();
            foreach (var kv in list) parts.Add($"{kv.Key} {kv.Value.Count} ({kv.Value.Bytes / (1 << 20)} MB)");
            return "; write-backs: " + string.Join("; ", parts);
        }

        private static string PipelineReasons()
        {
            var list = new List<KeyValuePair<string, long>>(PipelineWhyCounts());
            if (list.Count == 0) return "";
            list.Sort((a, b) => b.Value.CompareTo(a.Value));
            var parts = new List<string>();
            foreach (var kv in list) parts.Add($"{kv.Key} {kv.Value}");
            return "; small dispatches: " + string.Join("; ", parts);
        }

        private static string HomedCopyInReasons()
        {
            lock (s_homedCopyInWhy)
            {
                if (s_homedCopyInWhy.Count == 0) return "";
                var list = new List<KeyValuePair<string, long>>(s_homedCopyInWhy);
                list.Sort((a, b) => b.Value.CompareTo(a.Value));
                var parts = new List<string>();
                foreach (var kv in list) parts.Add($"{kv.Key} {kv.Value}");
                return " (last let go: " + string.Join("; ", parts) + ")";
            }
        }

        /// <summary>
        /// Keep the ranges held at homes when a pipeline laid out at homes starts (WasmResidency.BeginPipelined). Acts
        /// only with <see cref="KeepBuffersResident"/> on. Off, a pipeline start drops them all and homed weights are copied in again after each one.
        /// </summary>
        internal static bool KeepHomesAcrossPipelines { get; set; } = true;

        // What a pipeline candidate's own regions (scratch, structs) may need past its buffers: checked before they are laid out
        private const long CandidateMarginBytes = 1L << 20;

        /// <summary>The bytes the homes may take (0: half the maximum linear memory). For tests: a small budget forces evictions.</summary>
        internal static long ResidentBudgetBytes { get; set; }

        // Smaller buffers are copied faster than it pays to plan for them
        private const int KeepInPlaceFromBytes = 65536;
        private static long s_layoutCounter;
        private long _lastLayoutId;

        /// <summary>
        /// The bytes above the homes that buffers without a home may keep using between dispatches (or 4 x the bytes of the dispatch at hand, when that
        /// is more): their contents stay in the linear memory, written back to their buffers only when something needs them or their place. A larger
        /// window saves copies for a program with many live intermediates and costs that much linear memory, which never shrinks.
        /// </summary>
        public static long HeldRangeWindowBytes { get; set; } = 64L << 20;

        // The first 8-aligned place at or past `from` that overlaps none of `taken`
        private static long FirstFitAround(long from, long length, List<(long From, long To)> taken)
        {
            long at = (from + 7) & ~7L;
            for (bool moved = true; moved;)
            {
                moved = false;
                foreach (var t in taken) if (at < t.To && t.From < at + length) { at = (t.To + 7) & ~7L; moved = true; }
            }
            return at;
        }

        /// <summary>
        /// Homes on: the buffers without a home (packed past the homes by WasmResidency.Plan) keep the place the previous dispatch gave them when it
        /// is still above every home and free, as <see cref="KeepLayout"/> does without homes: packed afresh at each dispatch, a chain's large
        /// buffers moved (and were copied) at every step (SpawnDev.Codecs' VP9 decode, homes on with almost none homed: 328 -> 355 ms, 2026-12-18).
        /// Returns the end of the buffers.
        /// </summary>
        private long KeepUnhomedInPlace(List<WasmMemoryBuffer> buffers, long[] offsets, bool[] homed, long homesTop, long packedEnd)
        {
            long id = Interlocked.Increment(ref s_layoutCounter), last = _lastLayoutId;
            _lastLayoutId = id;
            var taken = new List<(long From, long To)>();
            var place = new long[buffers.Count];
            long end = homesTop, keptEnd = homesTop;
            bool anyKept = false;
            for (int i = 0; i < buffers.Count; i++)
            {
                place[i] = -1;
                if (homed[i]) continue;
                var b = buffers[i];
                long length = Math.Max(b.LengthInBytes, 8), at;
                // its whole range still held in the memory (written by an earlier dispatch, not written back): back there, found in place
                if (Residency.TryGetHeld(b, out int hs, out int ho, out int hl) && hs == 0 && hl == b.LengthInBytes && ho >= homesTop && (ho & 7) == 0)
                    at = ho;
                else if (last == 0 || b.LayoutId != last || b.LayoutLength != b.LengthInBytes || b.LengthInBytes < KeepInPlaceFromBytes || b.LayoutOffset < homesTop
                    || (b.LayoutOffset & 7) != 0) continue;
                else at = b.LayoutOffset;
                bool free = true;
                foreach (var t in taken) if (at < t.To && t.From < at + length) { free = false; break; }
                if (!free) continue;
                place[i] = at; taken.Add((at, at + length)); end = Math.Max(end, at + length); keptEnd = end; anyKept = true;
            }
            // the other held ranges stay unless this dispatch writes over them (WasmResidency.BeginDispatch): place the rest around them
            long looseTop = Residency.LooseTop;
            bool avoid = looseTop > homesTop;
            // Held ranges may use only a bounded window above the homes: max(64 MB, 4 x this dispatch's own bytes). A buffer that does not fit
            // around them inside it goes from the bottom, and BeginDispatch writes back what it covers, so their space is reused. Unbounded, each
            // buffer without a gap went past the highest held range and the memory crept to its 1 GB cap during SpawnDev.ILGPU.ML's Kokoro load
            // (757 grows; then every pipeline candidate's layout ended past the memory: no pipelining at all; Tuvok run 262).
            long heldLimit = homesTop + Math.Max(HeldRangeWindowBytes, 4 * Math.Max(packedEnd - homesTop, 0));
            if (anyKept || avoid)
            {
                for (int i = 0; i < buffers.Count; i++)
                {
                    if (homed[i] || place[i] >= 0) continue;
                    // 8-byte aligned: the last home ends where its buffer ends (a byte buffer of odd length), and a view placed there started at an
                    // odd address, where an atomic traps ("operation does not support unaligned accesses"; SpawnDev.Codecs' WebP and weight-pack
                    // kernels on 5.4.91, Geordi 2026-12-21)
                    long length = Math.Max(buffers[i].LengthInBytes, 8);
                    long at = Residency.FirstFitAroundLoose(homesTop, length, taken);
                    // no place inside the window: over held ranges, from the bottom. Always the same few places, so the other ranges stay until
                    // their buffers go away, never written back (going around the window instead, oldest first: 1.5 x the bytes written back at
                    // the same hits, ResidentBuffers_ManyHeldRanges_MemoryStaysInWindow, 2026-12-21)
                    if (at + length > heldLimit) at = FirstFitAround(homesTop, length, taken);
                    place[i] = at; taken.Add((at, at + length)); end = Math.Max(end, at + length);
                }
                // the gaps are zeroed past every home only when they lie past the buffers: keep the result only when it is not much larger, or, laid
                // out around held ranges, within the homes' budget (half the maximum memory): the memory grows once to hold the working set, instead
                // of a packed layout writing those ranges back and copying them in again at every dispatch (a model's pooled intermediates: ~1.2 GB a
                // sentence in ResidentBuffers_PooledSentence_Report, 2026-12-21)
                long limit = ResidentBudgetBytes > 0 ? ResidentBudgetBytes : (long)_maxLinearMemoryPages * 65536 / 2;
                // the dispatch's own regions (scratch, struct, shared, barrier) start where the buffers end: past every held range it lays out around,
                // or they would cover (and write back) the ranges above its last buffer
                if (avoid) end = Math.Max(end, (Math.Min(looseTop, heldLimit) + 7) & ~7L);
                if (end <= packedEnd + (packedEnd - homesTop) / 4 || (avoid && end <= Math.Min(limit, Math.Max(Math.Max(heldLimit, packedEnd), keptEnd))))
                {
                    for (int i = 0; i < buffers.Count; i++) if (!homed[i]) offsets[i] = place[i];
                }
                else end = packedEnd;
            }
            else end = packedEnd;
            for (int i = 0; i < buffers.Count; i++)
            {
                var b = buffers[i];
                b.LayoutId = id; b.LayoutOffset = (int)offsets[i]; b.LayoutLength = b.LengthInBytes;
            }
            return end;
        }

        /// <summary>
        /// Replaces the packed <paramref name="offsets"/> by a layout that leaves the large buffers of the previous dispatch where they are, the
        /// others in the gaps or behind them; keeps the packed one when that would leave much unused space. Returns the end of the buffers.
        /// Only a placement: whether a range really is still in place is decided by whoever holds it (WasmResidency, the pipeline worker).
        /// </summary>
        private int KeepLayout(List<(WasmMemoryBuffer buffer, int byteOffset)> buffers, List<int> offsets, int packedEnd)
        {
            long id = Interlocked.Increment(ref s_layoutCounter), last = _lastLayoutId;
            _lastLayoutId = id;
            int count = buffers.Count;
            long end = packedEnd;
            bool moved = false;
            for (int i = 0; i < count; i++)
            {
                var b = buffers[i].buffer;
                if (b.LayoutId == last && last != 0 && b.LayoutLength == b.LengthInBytes && b.LengthInBytes >= KeepInPlaceFromBytes && b.LayoutOffset != offsets[i])
                    moved = true;
            }
            if (moved)
            {
                var taken = new List<(long From, long To)>(count); // sorted, disjoint: they were one layout
                var place = new long[count];
                long kept = 0, used = 0;
                for (int i = 0; i < count; i++)
                {
                    var b = buffers[i].buffer;
                    used += b.LengthInBytes;
                    place[i] = -1;
                    if (b.LayoutId != last || b.LayoutLength != b.LengthInBytes || b.LengthInBytes < KeepInPlaceFromBytes) continue;
                    place[i] = b.LayoutOffset;
                    kept += b.LengthInBytes;
                    taken.Add((place[i], place[i] + b.LengthInBytes));
                }
                taken.Sort();
                for (int i = 0; i < count; i++)
                {
                    if (place[i] >= 0) continue;
                    long length = buffers[i].buffer.LengthInBytes, at = 0;
                    int slot = 0;
                    for (; slot < taken.Count && at + length > taken[slot].From; slot++)
                        at = (taken[slot].To + 7) & ~7L;
                    place[i] = at;
                    taken.Insert(slot, (at, at + length));
                }
                long keptEnd = 0;
                foreach (var t in taken) keptEnd = Math.Max(keptEnd, t.To);
                // the gaps are zeroed at every dispatch and count against the memory limit
                if (keptEnd <= packedEnd || (keptEnd - used <= kept / 4 && keptEnd < _maxLinearMemoryPages * 65536L / 2))
                {
                    for (int i = 0; i < count; i++) offsets[i] = (int)place[i];
                    end = keptEnd;
                }
            }
            for (int i = 0; i < count; i++)
            {
                var b = buffers[i].buffer;
                b.LayoutId = id; b.LayoutOffset = offsets[i]; b.LayoutLength = b.LengthInBytes;
            }
            return (int)end;
        }

        /// <summary>Buffers this dispatch provably does not write: every view of them is a read-only parameter (WasmParamAccess).</summary>
        private static HashSet<int>? CleanBuffers(HashSet<int> readView, HashSet<int> maybeWritten)
        {
            if (readView.Count == 0) return null;
            readView.ExceptWith(maybeWritten);
            return readView.Count == 0 ? null : readView;
        }

        /// <summary>Number of dispatches that took the pipelined path (diagnostic, process-wide).</summary>
        public static long PipelinedDispatchCount => s_pipelinedDispatchCount;

        /// <summary>Pipelined dispatches this accelerator has posted and not yet had answered (diagnostic).</summary>
        public int PipelinedInFlight => _pipelineInFlight;
        private static long s_pipelinedDispatchCount;

        // Pipeline state. One pipeline per accelerator at a time: it starts when a dispatch joins with nothing
        // in flight and ends when the last in-flight dispatch answers (EndPipeline). While it runs it holds the
        // pipeline worker (checked out of the pool) and this memory group's shared gate.
        private Worker? _pipelineWorker;
        private WorkerPool? _pipelinePool;
        private SemaphoreSlim? _pipelineGate;
        private int _pipelineInFlight;
        private int _pipelineEpoch;
        // Process-wide, so a worker's sequence numbers only ever grow, whichever accelerator uses it.
        private static int s_pipelineEpochCounter;
        private static long s_pipelineSeq;
        private long _pipelineLastPostedSeq, _pipelinePingedSeq;
        private long _pipelineLastProgress;
        private CancellationTokenSource? _pipelineWatchdogCts;
        // Set by RunKernelAsync when the launch it is running was posted to the pipeline (read by the
        // launcher right after the call returns, before anything else can run).
        private bool _lastLaunchPipelined;
        // The pipelined tasks in _pendingWork, so a later launch can tell "only pipelined work ahead of me".
        private readonly HashSet<Task> _pipelinedTasks = new();

        /// <summary>
        /// Cheap launch-time check: can this dispatch possibly join the pipeline? The memory checks come
        /// later (<see cref="TryJoinPipeline"/>).
        /// </summary>
        private bool IsPipelineCandidate(WasmCompiledKernel compiledKernel, object dimension, int costKey)
        {
            if (!EnablePipelinedDispatch || !_useSharedPool || !_firstDispatchDone || compiledKernel.HasBarriers)
                return false;
            var (x, y, z) = GetGridDimensions(dimension);
            long totalItems = (long)x * y * z;
            if (totalItems <= 0 || totalItems > NonBarrierMinItemsPerWorker)
                return false;
            // known to be worth several workers: the serialized path spreads it
            if (_kernelCosts.Count > 0 && WorkersFor(costKey, (int)totalItems) > 1)
                return PipelineWhy("small, but spread by its measured cost", false);
            return OnlyPipelinedWorkPending() || PipelineWhy("small, but serialized work pending", false);
        }

        // Why small flat dispatches did or did not pipeline (diagnostic, process-wide; ResidencyDiagnostic): SpawnDev.ILGPU.ML's Kokoro pipelined 170
        // of 1,816 dispatches a sentence, but ~120 in a block after homes were switched off and on again (Tuvok run 242)
        private static readonly Dictionary<string, long> s_pipelineWhy = new();
        private static bool PipelineWhy(string why, bool result)
        {
            lock (s_pipelineWhy) s_pipelineWhy[why] = s_pipelineWhy.GetValueOrDefault(why) + 1;
            return result;
        }

        /// <summary>Counts of <see cref="PipelineWhy"/> so far (diagnostic, for tests; process-wide).</summary>
        internal static Dictionary<string, long> PipelineWhyCounts() { lock (s_pipelineWhy) return new Dictionary<string, long>(s_pipelineWhy); }

        // How many dispatches the program queued before it last waited, and how many since; 0: it has not waited yet
        private int _launchesPerSync, _launchesSinceSync;

        /// <summary>
        /// Is starting a pipeline worth it for a dispatch over these buffers? The pipeline worker copies every buffer in anew for each pipeline,
        /// while the serialized path finds the ones of the previous dispatch in place, also after a wait. Against that the pipeline saves a round
        /// trip a dispatch. So large buffers and few dispatches before the program waits again stay serialized. A running pipeline is always joined.
        /// Measured 2026-12-17 (WasmPairLatency_Report): a round trip 0.2 ms, a copy 8 MB a ms.
        /// </summary>
        private bool WorthPipelining(List<(WasmMemoryBuffer buffer, int byteOffset)> buffers)
        {
            if (_pipelineInFlight > 0 || _launchesPerSync == 0 || !EnableBufferResidency || !KeepBuffersInPlace) return true;
            long bytes = 0;
            foreach (var (b, _) in buffers) bytes += b.LengthInBytes;
            return bytes / 8e6 <= 0.2 * Math.Max(_launchesPerSync, _launchesSinceSync);
        }

        /// <summary>True when every unfinished task in <see cref="_pendingWork"/> is on the pipeline.</summary>
        private bool OnlyPipelinedWorkPending()
        {
            foreach (var t in _pendingWork)
            {
                if (t.IsCompletedSuccessfully) continue;
                // A failed dispatch or copy: take the serialized path, which awaits it and reports the error.
                if (t.IsCompleted) return false;
                // Unfinished non-pipelined work (a serialized copy or host write, a barrier kernel): it runs on
                // the host or on other workers, so the pipeline worker cannot order itself behind it.
                if (!_pipelinedTasks.Contains(t)) return false;
            }
            return true;
        }

        /// <summary>
        /// Can an ordered host write / device copy go on the RUNNING pipeline? Only while one is in flight: with
        /// nothing queued the caller writes immediately, and with serialized work queued it must wait for that.
        /// </summary>
        private bool CanJoinRunningPipeline()
            => EnablePipelinedDispatch && _pipelineInFlight > 0 && _pipelineWorker != null && OnlyPipelinedWorkPending();

        /// <summary>Queues pipelined work (not a kernel) and returns its task; <paramref name="post"/> sends it.</summary>
        private Task PostPipelinedOp(string what, Action<Worker, long> post)
        {
            var worker = _pipelineWorker!;
            var state = _workerHandlers[worker];
            long seq = ++s_pipelineSeq;
            var tcs = new TaskCompletionSource();
            RegisterTcs(tcs);
            try { post(worker, seq); }
            catch { UnregisterTcs(tcs); throw; }
            _pipelineLastPostedSeq = seq;
            state.Pipeline.Enqueue(new PipelinedDispatch { Seq = seq, Tcs = tcs, DispNum = 0, KernelName = what });
            _pipelineInFlight++;
            _pendingWork.RemoveAll(t => t.IsCompletedSuccessfully);
            _pendingWork.Add(tcs.Task);
            _pipelinedTasks.Add(tcs.Task);
            return tcs.Task;
        }

        private static void EnsurePipeId(WasmMemoryBuffer buf)
        {
            if (buf.PipeId != 0) return;
            buf.PipeId = Interlocked.Increment(ref s_nextPipeBufferId);
            PipeJs.JSRef!.CallVoid("reg", buf.PipeId, buf.RawSharedBuffer);
        }

        /// <summary>
        /// Joins (or starts) the pipeline for a dispatch whose layout needs <paramref name="wasmPages"/>
        /// pages. False means take the serialized path.
        /// </summary>
        private bool TryJoinPipeline(int wasmPages, Dictionary<WasmMemoryBuffer, int>? argDispatchIntents, bool atHomes,
            List<(WasmMemoryBuffer buffer, int byteOffset)> buffers, List<int> offsets, int writesFrom, int writesTo)
        {
            List<WasmMemoryBuffer>? placed = null;
            if (atHomes) { placed = new List<WasmMemoryBuffer>(buffers.Count); foreach (var (b, _) in buffers) placed.Add(b); }
            if (WasmBackend.ForceGrowEachDispatch)
                return PipelineWhy("not joined: grow forced", false);
            // A buffer that has to be read from a host-write snapshot: the worker only sees SharedBuffer.
            if (argDispatchIntents != null)
                foreach (var kv in argDispatchIntents)
                    if (kv.Key.GetSnapshotForDispatch(kv.Value) != null)
                        return PipelineWhy("not joined: a host-write snapshot", false);
            if (_pipelineInFlight > 0)
            {
                // The pipeline holds the gate, so nobody else can have grown or replaced the memory.
                if (CachedWasmMemory == null || wasmPages > CachedWasmPages) return PipelineWhy($"not joined: memory too small for a running pipeline ({(atHomes ? "at homes" : "packed")})", false);
                PipelineWhy($"joined a running pipeline ({(atHomes ? "at homes" : "packed")})", true);
                // laid out at homes: its own buffers' held ranges and those it covers; laid out packed, it may overwrite any of them
                if (atHomes) Residency.BeginPipelined(placed!, offsets, writesFrom, writesTo);
                else Residency.FlushAll(drop: true, "pipelined dispatch laid out packed");
                return true;
            }

            var gate = SharedEntry.Gate;
            if (!gate.Wait(0))
                return PipelineWhy("not started: gate busy", false);
            // Memory must already be big enough: a create or grow is host work the queued dispatches would race.
            if (CachedWasmMemory == null || wasmPages > CachedWasmPages)
            {
                gate.Release();
                return PipelineWhy($"not started: memory too small ({(atHomes ? "at homes" : "packed")})", false);
            }
            var pool = GetSharedWorkerPool(1);
            var acquired = pool.Acquire(1);
            if (acquired.Count == 0)
            {
                gate.Release();
                return PipelineWhy("not started: no free worker", false);
            }
            var worker = acquired[0];
            _acquiredWorkers.Add(worker);
            EnsurePersistentHandlers(worker);
            _pipelineWorker = worker;
            _pipelinePool = pool;
            _activePool = pool;
            _pipelineGate = gate;
            // The pipeline worker reads the buffers' SharedArrayBuffers and overwrites the linear memory: the
            // ranges a serialized dispatch left here go back to their buffers first (under the gate just taken).
            // Laid out at homes (homed buffers at their homes, the rest past every home; the worker zeroes only past them), the pipeline leaves
            // the other held ranges alone: only those of its own buffers and those it covers go back (WasmResidency.BeginPipelined), here and at
            // each dispatch that joins. Dropping them all copied the weights in again after each pipeline (qwen2.5 on Wasm with homes on: no
            // copy-in saved, 2026-12-18).
            if (atHomes) Residency.BeginPipelined(placed!, offsets, writesFrom, writesTo);
            else Residency.FlushAll(drop: true, "pipeline start laid out packed");
            _pipelineEpoch = Interlocked.Increment(ref s_pipelineEpochCounter);
            _pipelineLastProgress = System.Diagnostics.Stopwatch.GetTimestamp();
            if (WasmDispatchWatchdogSeconds > 0)
            {
                _pipelineWatchdogCts = new CancellationTokenSource();
                _ = PipelineWatchdogAsync(_pipelineEpoch, _pipelineWatchdogCts.Token);
            }
            return PipelineWhy($"started a pipeline ({(atHomes ? "at homes" : "packed")})", true);
        }

        /// <summary>Posts one pipelined dispatch; the task completes when the worker answers it.</summary>
        /// <remarks>
        /// One interop call: every number goes in a packed header (byte[] crosses as one heap copy), the kernel
        /// arguments as one comma-joined string, and buffers and the worker script as ids the main-thread
        /// helper (<see cref="PipeJs"/>) resolves. Posting a DTO cost ~0.3 ms per dispatch (2026-09-28): the
        /// SpawnJS POCO marshaller sets each property, and each array ELEMENT, with its own interop call.
        /// </remarks>
        private Task PostPipelined(
            WasmCompiledKernel compiledKernel, int totalItems, int gridDimX, int gridDimY, int scratchBase,
            int groupSize, int realGroupDimX, int realGroupDimY, List<string> flatArgs, SpawnJSObject wasmMemory,
            int zeroEnd, WasmMemoryBuffer[] buffers, int[] ranges, byte[]? structBytes, int[]? structOffsets,
            int dispNum, int costKey, int zeroFrom)
        {
            var worker = _pipelineWorker!;
            var state = _workerHandlers[worker];
            var wasmBytes = compiledKernel.WasmBinary;
            // Same monotonic id rule as DispatchToWorkers (never an identity hash); forgets its workers after a flush
            var kernelCacheEntry = GetKernelCacheEntry(wasmBytes);
            var pipeJs = PipeJs;
            int scriptId = GetPipeScriptId(compiledKernel.HasSimdKernel, flatArgs.Count);

            // Header, in int32 words: epoch, sequence (high, low), script id, kernel id, startIdx, endIdx, scratch, zero bytes, zero from,
            // param count + params, buffer count + (id, source offset, memory offset, length) each, struct
            // count + (memory offset, length) each; then the struct bytes. Order must match PipeJsSource.post.
            var p = BuildWorkerParams(false, gridDimX, gridDimY, scratchBase, 0, 0, 0, 0, groupSize, 0,
                realGroupDimX, realGroupDimY, 0, 1, 0, 0);
            int structCount = structOffsets == null ? 0 : structOffsets.Length / 2;
            int words = 10 + 1 + p.Length + 1 + buffers.Length * 4 + 1 + structCount * 2;
            var head = new int[words];
            int k = 0;
            long seq = ++s_pipelineSeq;
            head[k++] = _pipelineEpoch;
            head[k++] = (int)(seq >> 32);
            head[k++] = (int)(seq & 0xFFFFFFFF);
            head[k++] = scriptId;
            head[k++] = kernelCacheEntry.KernelId;
            head[k++] = 0;
            head[k++] = totalItems;
            head[k++] = scratchBase;
            head[k++] = zeroEnd;
            head[k++] = zeroFrom; // laid out at homes: zero only [zeroFrom, zeroEnd), below lie other buffers' homes
            head[k++] = p.Length;
            foreach (var v in p) head[k++] = v;
            head[k++] = buffers.Length;
            for (int i = 0; i < buffers.Length; i++)
            {
                var buf = buffers[i];
                EnsurePipeId(buf);
                head[k++] = buf.PipeId;
                head[k++] = ranges[i * 3];
                head[k++] = ranges[i * 3 + 1];
                head[k++] = ranges[i * 3 + 2];
            }
            head[k++] = structCount;
            for (int i = 0; i < structCount * 2; i++) head[k++] = structOffsets![i];
            var headBytes = new byte[words * 4 + (structBytes?.Length ?? 0)];
            System.Buffer.BlockCopy(head, 0, headBytes, 0, words * 4);
            if (structBytes != null) System.Buffer.BlockCopy(structBytes, 0, headBytes, words * 4, structBytes.Length);

            bool firstTimeOnWorker = kernelCacheEntry.Workers.Add(worker);
            var tcs = new TaskCompletionSource();
            RegisterTcs(tcs);
            long profPost = WasmDispatchProfile.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            try
            {
                pipeJs.JSRef!.CallVoid("post", worker, wasmMemory, headBytes, string.Join(",", flatArgs),
                    firstTimeOnWorker ? wasmBytes : null, EnableBufferResidency, CachedWasmMemoryId, costKey);
            }
            catch
            {
                UnregisterTcs(tcs);
                if (firstTimeOnWorker) kernelCacheEntry.Workers.Remove(worker);
                if (_pipelineInFlight == 0) EndPipeline(returnWorker: true);
                throw;
            }
            _pipelineLastPostedSeq = seq;
            state.Pipeline.Enqueue(new PipelinedDispatch
            {
                Seq = seq,
                Tcs = tcs,
                DispNum = dispNum,
                KernelName = compiledKernel.EntryPoint?.Name ?? "<unknown>",
            });
            _pipelineInFlight++;
            _lastLaunchPipelined = true;
            s_pipelinedDispatchCount++;
            if (profPost != 0)
            {
                WasmDispatchProfile.Add(ref WasmDispatchProfile.PostTicks, profPost);
                WasmDispatchProfile.Dispatches++;
                WasmDispatchProfile.WorkersUsed++;
            }
            return tcs.Task;
        }

        /// <summary>
        /// Main-thread helper for pipelined dispatch: builds the worker message from the packed header (see
        /// <see cref="PostPipelined"/>) and reads the worker's answer, so each is ONE interop call. Buffers are
        /// held as WeakRefs - the helper never keeps a buffer's memory alive; the buffer's own SharedBuffer
        /// handle does, until it is disposed (which also removes the entry, <see cref="UnregisterPipeBuffer"/>).
        /// </summary>
        private const string PipeJsSource = @"(function () {
  const bufs = new Map();
  const scripts = [];
  return {
    reg: function (id, sab) { bufs.set(id, new WeakRef(sab)); },
    unreg: function (id) { bufs.delete(id); },
    script: function (id, text) { scripts[id] = text; },
    wt: 0,
    costs: [],
    takeCosts: function () { const c = this.costs; this.costs = []; return c; },
    ack: function (e) {
      const d = e.data;
      if (!d || !d.s) return 0;
      if (d.ack) {
        this.wt += d.wt || 0;
        if (!d.c) return d.s;
        for (const v of d.c) this.costs.push(v);
        return d.s + 0.5; // costs to take
      }
      return -d.s;
    },
    takeWt: function () { const w = this.wt; this.wt = 0; return w; },
    ping: function (worker) { worker.postMessage({ ping: true }); },
    // a serialized dispatch (WasmAccelerator.PostToWorker): the same message a posted WasmFlat / WasmBarrierDispatchMessage made
    serial: function (worker, memory, head, args, wasmBytes) {
      if (head.byteOffset & 3) head = head.slice();
      const h = new Int32Array(head.buffer, head.byteOffset, head.byteLength >> 2);
      const m = { script: scripts[h[0]], wasmBytes: wasmBytes || null, kernelId: h[1], clearModuleCache: h[2] !== 0, memory: memory, mid: h[3],
        p: Array.from(h.subarray(8)), a: args.length ? args.split(',') : [] };
      if (h[7]) { m.threadStart = h[4]; m.threadEnd = h[5]; m.yieldStateAddr = h[6]; } else { m.startIdx = h[4]; m.endIdx = h[5]; m.myScratch = h[6]; }
      worker.postMessage(m);
    },
    sab: function (id) {
      const ref = bufs.get(id);
      const sab = ref ? ref.deref() : undefined;
      if (!sab) throw new Error('pipelined dispatch: buffer ' + id + ' is not registered (disposed?)');
      return sab;
    },
    write: function (worker, pe, hi, lo, dstId, off, staged) {
      worker.postMessage({ pl: true, pw: true, pe: pe, sq: hi * 4294967296 + (lo >>> 0), dst: this.sab(dstId), dstId: dstId, off: off, b: staged },
        [staged.buffer]);
    },
    copy: function (worker, pe, hi, lo, dstId, doff, srcId, soff, n) {
      worker.postMessage({ pl: true, pc: true, pe: pe, sq: hi * 4294967296 + (lo >>> 0), dst: this.sab(dstId), dstId: dstId, doff: doff,
        src: this.sab(srcId), srcId: srcId, soff: soff, n: n });
    },
    err: function (e) { const d = e.data; return (d && d.error) ? String(d.error) : 'Unknown worker error'; },
    post: function (worker, memory, head, args, wasmBytes, res, mid, ck) {
      if (head.byteOffset & 3) head = head.slice();
      const h = new Int32Array(head.buffer, head.byteOffset, head.byteLength >> 2);
      let k = 0;
      const pe = h[k++], sq = h[k++] * 4294967296 + (h[k++] >>> 0), sid = h[k++], kid = h[k++], startIdx = h[k++], endIdx = h[k++], myScratch = h[k++], z = h[k++], zf = h[k++];
      const np = h[k++];
      const p = Array.from(h.subarray(k, k + np)); k += np;
      const nb = h[k++];
      const pb = new Array(nb), pi = new Int32Array(nb * 3), bid = res ? new Int32Array(nb) : null;
      for (let i = 0; i < nb; i++) {
        const id = h[k++];
        const ref = bufs.get(id);
        const sab = ref ? ref.deref() : undefined;
        if (!sab) throw new Error('pipelined dispatch: buffer ' + id + ' is not registered (disposed?)');
        if (bid) bid[i] = id;
        pb[i] = sab; pi[3 * i] = h[k++]; pi[3 * i + 1] = h[k++]; pi[3 * i + 2] = h[k++];
      }
      const ns = h[k++];
      let swo = null, swb = null;
      if (ns > 0) { swo = new Int32Array(h.subarray(k, k + 2 * ns)); k += 2 * ns; swb = head.slice(k * 4); }
      worker.postMessage({
        pl: true, pe: pe, sq: sq, script: scripts[sid], wasmBytes: wasmBytes, kernelId: kid, ck: ck, memory: memory, mid: mid || undefined,
        startIdx: startIdx, endIdx: endIdx, myScratch: myScratch, p: p,
        a: args.length ? args.split(',') : [], z: z, zf: zf, pb: pb, pi: pi, bid: bid, swb: swb, swo: swo
      });
    }
  };
})()";

        private static SpawnJSObject? s_pipeJs;
        private static SpawnJSObject PipeJs => s_pipeJs ??= SpawnJSRuntime.Instance.Call<string, SpawnJSObject>("eval", PipeJsSource);
        private static int s_nextPipeBufferId;
        private static int s_nextPipeScriptId;
        private static readonly Dictionary<(bool, int), int> s_pipeScriptIds = new();

        private static readonly Dictionary<(bool, bool, int), int> s_postScriptIds = new();

        /// <summary>
        /// Posts a serialized dispatch's message to one worker in ONE interop call: the worker script by id (registered with the helper once per
        /// shape), every number in one packed header. The message the worker receives is the same as a posted WasmFlatDispatchMessage /
        /// WasmBarrierDispatchMessage. Posting those DTOs cost ~0.036 ms a worker (SpawnJS sets each property, and each array element, with an
        /// interop call of its own): 0.36 ms for a dispatch over 10 workers (2026-12-18, WasmDispatchProfile_Serialized_Report).
        /// </summary>
        private void PostToWorker(Worker worker, bool barrier, bool hasSimd, int argCount, byte[]? wasmBytes, int kernelId, bool clearCache,
            SpawnJSObject memory, int start, int end, int third, int[] p, string args)
        {
            var key = (barrier, hasSimd && !barrier, argCount);
            if (!s_postScriptIds.TryGetValue(key, out int sid))
            {
                sid = ++s_nextPipeScriptId;
                PipeJs.JSRef!.CallVoid("script", sid, GetWorkerScript(barrier, hasSimd, argCount));
                s_postScriptIds[key] = sid;
            }
            var head = new int[8 + p.Length];
            head[0] = sid; head[1] = kernelId; head[2] = clearCache ? 1 : 0; head[3] = CachedWasmMemoryId;
            head[4] = start; head[5] = end; head[6] = third; head[7] = barrier ? 1 : 0;
            System.Array.Copy(p, 0, head, 8, p.Length);
            var bytes = new byte[head.Length * 4];
            System.Buffer.BlockCopy(head, 0, bytes, 0, bytes.Length);
            PipeJs.JSRef!.CallVoid("serial", worker, memory, bytes, args, wasmBytes);
        }

        private static int GetPipeScriptId(bool hasSimd, int argCount)
        {
            if (s_pipeScriptIds.TryGetValue((hasSimd, argCount), out int id)) return id;
            id = ++s_nextPipeScriptId;
            PipeJs.JSRef!.CallVoid("script", id, GetWorkerScript(false, hasSimd, argCount));
            s_pipeScriptIds[(hasSimd, argCount)] = id;
            return id;
        }

        /// <summary>A buffer used by a pipelined dispatch is being disposed: drop it from the helper.</summary>
        internal static void UnregisterPipeBuffer(int pipeId)
        {
            if (pipeId != 0 && s_pipeJs != null)
                s_pipeJs.JSRef!.CallVoid("unreg", pipeId);
        }

        /// <summary>
        /// The pipeline worker answered: every queued dispatch up to <paramref name="seq"/> is done, except that
        /// with an <paramref name="error"/> the dispatch <paramref name="seq"/> itself failed.
        /// </summary>
        private void CompletePipelined(Worker worker, WorkerDispatchState state, long seq, string? error)
        {
            if (seq <= 0) return; // not a pipeline answer
            var done = new List<PipelinedDispatch>();
            PipelinedDispatch? failed = null;
            while (state.Pipeline.Count > 0 && state.Pipeline.Peek().Seq <= seq)
            {
                var entry = state.Pipeline.Dequeue();
                UnregisterTcs(entry.Tcs);
                if (error != null && entry.Seq == seq) failed = entry;
                else done.Add(entry);
            }
            if (done.Count == 0 && failed == null) return; // an answer this pipeline already had
            _pipelineInFlight = state.Pipeline.Count;
            _pipelineLastProgress = System.Diagnostics.Stopwatch.GetTimestamp();
            // Release the worker and the gate BEFORE completing the tasks: a continuation may be the next
            // serialized dispatch, which needs both.
            if (_pipelineInFlight == 0)
                EndPipeline(returnWorker: true);
            foreach (var entry in done)
                entry.Tcs.TrySetResult();
            failed?.Tcs.TrySetException(new Exception(
                $"[Wasm] Worker error (pipelined): {error} | kernel={failed.KernelName} disp={failed.DispNum}"));
        }

        /// <summary>
        /// Something is about to wait for queued work: ask the pipeline worker to answer as soon as it reaches
        /// this point (it otherwise batches its answers on a short timer). Cheap no-op when nothing is queued
        /// or everything posted has already been asked for.
        /// </summary>
        private void RequestPipelineAck()
        {
            if (_pipelineInFlight == 0 || _pipelineWorker == null || _pipelinePingedSeq == _pipelineLastPostedSeq)
                return;
            _pipelinePingedSeq = _pipelineLastPostedSeq;
            PipeJs.JSRef!.CallVoid("ping", _pipelineWorker);
        }

        /// <summary>
        /// Fails every queued pipelined dispatch (worker-level error or watchdog). The worker is NOT returned
        /// to the pool - it may still be running - it stays checked out and Dispose terminates it, as for a
        /// serialized dispatch that hangs.
        /// </summary>
        private void AbortPipeline(Exception ex)
        {
            var worker = _pipelineWorker;
            var entries = new List<PipelinedDispatch>();
            if (worker != null && _workerHandlers.TryGetValue(worker, out var state))
            {
                while (state.Pipeline.Count > 0) entries.Add(state.Pipeline.Dequeue());
            }
            _pipelineInFlight = 0;
            EndPipeline(returnWorker: false);
            foreach (var e in entries)
            {
                UnregisterTcs(e.Tcs);
                e.Tcs.TrySetException(ex);
            }
        }

        private void EndPipeline(bool returnWorker)
        {
            var worker = _pipelineWorker;
            _pipelineWorker = null;
            if (worker != null && returnWorker)
            {
                _acquiredWorkers.Remove(worker);
                _pipelinePool?.Return(worker);
            }
            _pipelinePool = null;
            _pipelinedTasks.Clear();
            if (_pipelineWatchdogCts != null)
            {
                _pipelineWatchdogCts.Cancel();
                _pipelineWatchdogCts.Dispose();
                _pipelineWatchdogCts = null;
            }
            var gate = _pipelineGate;
            _pipelineGate = null;
            gate?.Release();
        }

        /// <summary>
        /// Fails the pipeline if it makes no progress (no dispatch answered) for
        /// <see cref="WasmDispatchWatchdogSeconds"/>. One timer per pipeline, cancelled when it drains.
        /// </summary>
        private async Task PipelineWatchdogAsync(int epoch, CancellationToken ct)
        {
            long limit = (long)WasmDispatchWatchdogSeconds * System.Diagnostics.Stopwatch.Frequency;
            try
            {
                while (true)
                {
                    long remaining = _pipelineLastProgress + limit - System.Diagnostics.Stopwatch.GetTimestamp();
                    if (remaining > 0)
                        await Task.Delay(TimeSpan.FromSeconds((double)remaining / System.Diagnostics.Stopwatch.Frequency)
                            + TimeSpan.FromMilliseconds(1), ct);
                    if (ct.IsCancellationRequested || epoch != _pipelineEpoch || _pipelineInFlight == 0 || _disposed)
                        return;
                    if (System.Diagnostics.Stopwatch.GetTimestamp() - _pipelineLastProgress >= limit)
                    {
                        var head = _pipelineWorker != null && _workerHandlers.TryGetValue(_pipelineWorker, out var st)
                            && st.Pipeline.Count > 0 ? st.Pipeline.Peek() : null;
                        AbortPipeline(new TimeoutException(
                            $"[Wasm] Dispatcher hang watchdog fired after {WasmDispatchWatchdogSeconds}s with no pipelined dispatch " +
                            $"completing. kernel={head?.KernelName ?? "<unknown>"} disp={head?.DispNum} queued={_pipelineInFlight}. " +
                            $"Likely infinite-loop kernel. Set WasmAccelerator.WasmDispatchWatchdogSeconds higher if this is a " +
                            $"legitimately-slow kernel."));
                        return;
                    }
                }
            }
            catch (OperationCanceledException) { }
        }

        /// <summary>
        /// Dispatches the Wasm kernel across multiple Web Workers for true Wasm multithreading.
        /// For barrier kernels: distributes groups across workers. Each worker runs all threads within its groups.
        /// For non-barrier kernels: distributes items across workers with flat range dispatch.
        /// </summary>
        /// <summary>
        /// Minimum work items per worker for a kernel without barriers: a dispatch of N items uses
        /// ceil(N / this) workers, capped at the pool size. MEASURED 2026-09-28 (BackendTestBase.LaunchCost):
        /// a 32-element kernel spread over 10 workers spent 0.65 ms posting and 0.92 ms waiting per dispatch.
        /// Waking an idle worker costs more than splitting saves until the grid is large: 64K light elements
        /// took 1.0 ms on one worker vs 3.8 ms on four; 256K took 2.4 ms on four vs 4.3 ms on ten
        /// (LaunchCost_WasmWorkerSizing_Sweep, after the shape-only worker scripts).
        /// </summary>
        public static int NonBarrierMinItemsPerWorker { get; set; } = 65536;

        /// <summary>
        /// Give a kernel without barriers more workers than <see cref="NonBarrierMinItemsPerWorker"/> does when its measured time is
        /// worth it (default on). The item count says nothing about a kernel whose items do much work each: a 512 x 512 x 512 matrix
        /// multiply with 32 columns per item has 8,192 items and ran on one worker, 8.8 ms, against 2.2 ms on ten. Each worker reports
        /// the time of its kernel loop, and the next dispatch of that kernel and item count gets one worker per
        /// <see cref="WorkerShareMs"/> of it. The first dispatch goes by the item count.
        /// </summary>
        public static bool SizeWorkersByCost { get; set; } = true;

        /// <summary>
        /// A kernel with barriers gets at most one worker per this many threads of the whole dispatch (1: one worker per thread of a group, up to the
        /// pool, as before). Every worker runs a slice of the threads of each group, and all of them meet at each barrier; for a dispatch of a few
        /// small groups the meetings and the messages to every worker cost more than the work.
        /// </summary>
        public static int BarrierMinThreadsPerWorker { get; set; } = 1;

        /// <summary>
        /// A kernel with barriers runs on the pool the first time per kernel and shape (groups, group size); if that took less than 3 ms, it runs once
        /// on one worker, and from then on on the faster of the two (default on). Each worker runs a slice of every group's threads and all meet at
        /// each barrier: for a few small groups that costs more than the work. Three groups of 16 threads: 1.0 -> 0.23 ms a dispatch.
        /// <see cref="BarrierMinThreadsPerWorker"/> above 1 takes precedence.
        /// </summary>
        public static bool ChooseBarrierWorkersByTime { get; set; } = true;

        // Measured 2026-12-17 (WasmBarrierWorkers_Report): 3 groups of 16-64 threads 1.0 ms on the pool, 0.23 on one worker; 64 x 64 1.5 -> 0.45.
        // One worker is tried only for a dispatch that took less than this on the pool: a heavy one (a radix sort pass) never runs a slow trial.
        internal const double BarrierOneWorkerBelowMs = 3.0;

        /// <summary>The times of a barrier dispatch on the pool and on one worker, by kernel and shape.</summary>
        private sealed class BarrierChoice
        {
            // the last runs of each; the estimate is their minimum: interference (another page, a GC, the browser) only ever adds time, and one
            // slow run in an average kept one worker from being tried again for hundreds of dispatches (2026-12-17: 0.2 ms runs read as 5-9 ms)
            private readonly double[] _pool = new double[8], _one = new double[8];
            public int PoolRuns, OneRuns, Runs;
            public double Pool => Best(_pool, PoolRuns);
            public double One => Best(_one, OneRuns);
            private static double Best(double[] runs, int count)
            {
                if (count == 0) return -1;
                double best = double.MaxValue;
                for (int i = 0; i < Math.Min(count, runs.Length); i++) best = Math.Min(best, runs[i]);
                return best;
            }
            public void Add(bool oneWorker, double ms)
            {
                if (oneWorker) _one[OneRuns++ % _one.Length] = ms;
                else _pool[PoolRuns++ % _pool.Length] = ms;
            }
            /// <summary>
            /// Two runs of each (runs in which a worker first compiled the module are not counted), then the faster one. The other runs again every
            /// 32nd time while the two are close, every 256th otherwise: for a heavy kernel one worker is many times slower, and retrying it every
            /// 32nd time cost the radix sorts 10 %.
            /// </summary>
            public bool PreferOne()
            {
                if (PoolRuns < 2) return false;
                if (OneRuns < 2) return true;
                bool one = One < Pool;
                double ratio = one ? Pool / One : One / Pool;
                return ++Runs % (ratio < 1.5 ? 32 : 256) == 0 ? !one : one;
            }
        }
        private readonly Dictionary<(int Kernel, int Groups, int Size), BarrierChoice> _barrierChoices = new();

        /// <summary>Diagnostic: what the timed choice recorded for each barrier kernel and shape (groups x size: pool / one worker ms, runs).</summary>
        public string BarrierChoicesDiagnostic => string.Join("; ", _barrierChoices.Select(kv =>
            $"k{kv.Key.Kernel} {kv.Key.Groups}x{kv.Key.Size}: pool {kv.Value.Pool:F3} ({kv.Value.PoolRuns}) one {kv.Value.One:F3} ({kv.Value.OneRuns})"));

        private void LearnBarrierTime((int Kernel, int Groups, int Size) key, bool oneWorker, double ms)
        {
            if (!_barrierChoices.TryGetValue(key, out var choice))
            {
                if (_barrierChoices.Count >= 4096) _barrierChoices.Clear();
                _barrierChoices[key] = choice = new BarrierChoice();
            }
            choice.Add(oneWorker, ms);
        }

        // Measured 2026-12-17 (WithinThreadSimd tests, WasmWorkers_HeavyThreads_Report): 8.8 ms of work is fastest on 6-10 workers, 1.15 ms on 2-4
        // (0.77 ms), 0.25 ms on one. Below SpreadFromMs the dispatch stays on the pipeline: leaving it costs a round trip.
        internal const double WorkerShareMs = 0.4;

        /// <summary>
        /// A kernel without barriers gets more workers than the thread count gives only from this measured time on (ms); below it, it stays on the
        /// item-count rule (and, when small, on the pipeline). Default 1.5.
        /// </summary>
        public static double SpreadFromMs { get; set; } = 1.5;
        // The worker mentions a pipelined dispatch's time only from here on (WorkerPool.cs uses the same number)
        internal const double ReportCostFromMs = 1.0;

        // Measured one-worker time by kernel and item count, and the last time per item of each kernel for item counts not seen yet
        private readonly Dictionary<(int Kernel, int Items), double> _kernelCosts = new();
        private readonly Dictionary<int, double> _kernelItemCosts = new();

        // A cost key per (kernel, hash of its scalar arguments): one kernel launched with the same item count over different shapes (rows a thread
        // = N / 128) is different work, and keyed by kernel and item count alone the last shape measured gave its time to all (Tuvok, 2026-12-17)
        private readonly Dictionary<(int Kernel, int Args), int> _costKeys = new();
        private readonly List<int> _costKeyKernels = new() { 0 };

        private int CostKeyFor(WasmCompiledKernel compiledKernel, object[] args)
        {
            var hash = new HashCode();
            foreach (var arg in args)
            {
                // the views (their buffers and offsets change from call to call) and the index (the item count is in the key) are left out
                if (arg is null || arg is IArrayView || arg is Index1D || arg is Index2D || arg is Index3D || arg is KernelConfig) continue;
                var type = arg.GetType();
                if (type.IsPrimitive || type.IsEnum) hash.Add(arg);
                else if (type.IsValueType && !ContainsView(type)) hash.Add(arg);
            }
            var key = (GetKernelCacheEntry(compiledKernel.WasmBinary).KernelId, hash.ToHashCode());
            if (!_costKeys.TryGetValue(key, out int id))
            {
                if (_costKeys.Count >= 4096) { _costKeys.Clear(); _costKeyKernels.RemoveRange(1, _costKeyKernels.Count - 1); _kernelCosts.Clear(); }
                _costKeys[key] = id = _costKeyKernels.Count;
                _costKeyKernels.Add(key.Item1);
            }
            return id;
        }

        private static readonly System.Collections.Concurrent.ConcurrentDictionary<Type, bool> s_containsView = new();
        [UnconditionalSuppressMessage("Trimming", "IL2070", Justification = global::ILGPU.Util.TrimmingAnnotations.RootedViewMembers)]
        private static bool ContainsView(Type type) => s_containsView.GetOrAdd(type, t =>
        {
            foreach (var f in t.GetFields(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance))
                if (typeof(IArrayView).IsAssignableFrom(f.FieldType) || !f.FieldType.IsValueType) return true;
            return false;
        });

        private void LearnCost(int costKey, int items, double ms)
        {
            if (items <= 0 || !(ms >= 0) || costKey <= 0 || costKey >= _costKeyKernels.Count) return;
            if (_kernelCosts.Count >= 4096) { _kernelCosts.Clear(); _kernelItemCosts.Clear(); }
            _kernelCosts[(costKey, items)] = ms;
            _kernelItemCosts[_costKeyKernels[costKey]] = ms / items;
        }

        /// <summary>Workers for a flat dispatch: by item count, or more when its measured time is worth them.</summary>
        private int WorkersFor(int costKey, int totalItems)
        {
            int byItems = Math.Min(_workerCount, Math.Max(1, (int)(((long)totalItems + NonBarrierMinItemsPerWorker - 1) / NonBarrierMinItemsPerWorker)));
            if (!SizeWorkersByCost) return byItems;
            if (!_kernelCosts.TryGetValue((costKey, totalItems), out double ms))
            {
                // not measured with these arguments: the kernel's last time per item, whatever its arguments were
                if (costKey <= 0 || costKey >= _costKeyKernels.Count || !_kernelItemCosts.TryGetValue(_costKeyKernels[costKey], out double perItem)) return byItems;
                ms = perItem * totalItems;
            }
            if (ms < SpreadFromMs) return byItems;
            return Math.Max(byItems, (int)Math.Min(Math.Min(_workerCount, totalItems), Math.Ceiling(ms / WorkerShareMs)));
        }

        // The worker payloads (and the response SpawnJS constructs) are read/written by reflection: root their
        // properties and constructors unconditionally - see WebGLAccelerator.InitializeGLWorker for why the
        // class-level [DynamicallyAccessedMembers] alone is not enough.
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.PublicConstructors, typeof(WasmBarrierDispatchMessage))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.PublicConstructors, typeof(WasmFlatDispatchMessage))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.PublicConstructors, typeof(WasmDispatchResponse))]
        private async Task DispatchToWorkers(
            int totalItems,
            int gridDimX,
            int gridDimY,
            int scratchBase,
            int scratchPerThread,
            int sharedMemBase,
            int barrierBase,
            int fenceSlot,
            int yieldStateRegionBase,
            WasmCompiledKernel compiledKernel,
            int groupSize,
            int numGroups,
            int realGroupDimX,
            int realGroupDimY,
            List<string> flatArgs,
            byte[] wasmBytes,
            SpawnJSObject wasmMemory,
            SharedArrayBuffer memoryBuffer,
            List<int> bufferOffsets,
            List<(WasmMemoryBuffer buffer, int byteOffset)> bufferInfos,
            List<(int minByte, int maxByte)> bufferRanges,
            HashSet<int> writtenBufferIndices,
            bool traceFoundAnyBufferWrite,
            int[] hostWriteSnapshot,
            HashSet<int> bufIndicesReadFromSnapshot,
            int dynamicSharedElements = 0,
            int dispNum = 0,
            int costKey = 0,
            HashSet<int>? cleanBuffers = null)
        {
            bool hasBarriers = compiledKernel.HasBarriers;
            (int Kernel, int Groups, int Size)? barrierKey = null;

            int workerCount;
            int phaseCount = compiledKernel.PhaseCount;
            if (hasBarriers)
            {
                // Full hardwareConcurrency for barrier kernels.
                // Pure spin barrier provides correct seq_cst ordering.
                workerCount = Math.Min(_workerCount, groupSize);
                // a small dispatch: fewer workers, each running more of a group's threads as fibers (BarrierMinThreadsPerWorker)
                if (BarrierMinThreadsPerWorker > 1)
                    workerCount = Math.Max(1, Math.Min(workerCount, (int)(((long)totalItems + BarrierMinThreadsPerWorker - 1) / BarrierMinThreadsPerWorker)));
                else if (workerCount > 1 && ChooseBarrierWorkersByTime)
                {
                    // the faster of the pool and one worker, once both were timed for this kernel and shape
                    barrierKey = (GetKernelCacheEntry(compiledKernel.WasmBinary).KernelId, numGroups, groupSize);
                    if (_barrierChoices.TryGetValue(barrierKey.Value, out var choice) && choice.Pool < BarrierOneWorkerBelowMs
                        && choice.PreferOne())
                        workerCount = 1;
                }
                int fibersPerWorker = (groupSize + workerCount - 1) / workerCount;
                workerCount = (groupSize + fibersPerWorker - 1) / fibersPerWorker;
                if (workerCount < 1) workerCount = 1;
            }
            else
            {
                // Non-barrier: one worker per NonBarrierMinItemsPerWorker items, up to the full pool. Every
                // worker costs a postMessage plus a completion round trip whether it has 3 items or 3 million,
                // so spreading a small dispatch over the whole pool is slower than running it on one worker.
                // More when the measured time of this kernel is worth it (SizeWorkersByCost).
                workerCount = WorkersFor(costKey, totalItems);
            }

            if (WasmBackend.VerboseLogging) WasmBackend.Log($"[Wasm] Dispatch: workers={workerCount}, items={totalItems}, barriers={hasBarriers}, gs={groupSize}, ng={numGroups}, phases={phaseCount}");

            // Dump barrier kernel binary for debugging (only when verbose)
            if (hasBarriers && WasmBackend.VerboseLogging)
            {
                WasmBackend.Log($"[Wasm_DUMP_START] dispatch={_dispatchCount} size={wasmBytes.Length} phases={phaseCount} spt={scratchPerThread} shm={sharedMemBase} bar={barrierBase}");
                var b64 = Convert.ToBase64String(wasmBytes);
                for (int ci = 0; ci < b64.Length; ci += 1000)
                    WasmBackend.Log($"[Wasm_DUMP] {b64.Substring(ci, Math.Min(1000, b64.Length - ci))}");
                WasmBackend.Log("[Wasm_DUMP_END]");
            }

            long profT = WasmDispatchProfile.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            if (WasmDispatchProfile.Enabled) { WasmDispatchProfile.Dispatches++; WasmDispatchProfile.WorkersUsed += workerCount; }
            // The worker script depends only on the kernel's SHAPE; the per-dispatch numbers and the kernel
            // arguments travel in the message (d.p / d.a) - see GetWorkerScript.
            int maxYieldIters = Math.Max(10000, compiledKernel.BarrierCount * Math.Max(phaseCount, 1) * 250);
            var workerScript = GetWorkerScript(hasBarriers, compiledKernel.HasSimdKernel, flatArgs.Count);
            var workerArgs = flatArgs.ToArray();
            string workerArgsJoined = string.Join(",", workerArgs);
            var workerParams = BuildWorkerParams(
                hasBarriers, gridDimX, gridDimY, scratchBase, scratchPerThread,
                sharedMemBase, barrierBase, fenceSlot, groupSize, numGroups, realGroupDimX, realGroupDimY,
                dynamicSharedElements, workerCount, maxYieldIters,
                // Zero region covers shared memory + barrier counters only.
                // MUST NOT include fence slots — the group barrier uses fenceSlot+16/+20
                // immediately after the zero loop. If a slow worker zeroes the arrival
                // counter after a fast worker already incremented it, both deadlock.
                // Fence slots self-manage via the barrier protocol (last worker resets).
                fenceSlot - sharedMemBase);

            // Resolve the pool: the process-shared persistent pool for default-WorkerCount
            // accelerators (created once per tab, reused across every accelerator — no per-test
            // create/terminate churn; see s_sharedWorkerPool), or a private pool for explicit-
            // WorkerCount accelerators (so a stress test's large count can't inflate the shared pool).
            if (WasmDispatchProfile.Enabled) { WasmDispatchProfile.ScriptChars += workerScript.Length; profT = WasmDispatchProfile.Add(ref WasmDispatchProfile.ScriptTicks, profT); }
            WorkerPool pool;
            if (_useSharedPool)
            {
                pool = GetSharedWorkerPool(workerCount);
            }
            else
            {
                if (_ownPool == null)
                    _ownPool = new WorkerPool(workerCount, useAsync: true);
                else
                    _ownPool.EnsureSize(workerCount, useAsync: true);
                pool = _ownPool;
            }
            _activePool = pool;
            var workers = pool.Acquire(workerCount);
            // If the pool didn't have enough idle workers (e.g. another live accelerator holds
            // some — not the PMT sequential case), grow and re-acquire.
            if (workers.Count < workerCount)
            {
                var shortfall = workerCount - workers.Count;
                pool.EnsureSize(pool.Size + shortfall, useAsync: true);
                var extra = pool.Acquire(shortfall);
                workers.AddRange(extra);
            }
            // Track checked-out workers so Dispose can reclaim any still in flight instead of
            // stranding them (which would drain the shared pool's available queue and balloon it).
            foreach (var acquired in workers)
                _acquiredWorkers.Add(acquired);

            // Per-kernel worker initialization tracking. Look up (or create) the
            // KernelCacheEntry for this kernel's wasmBytes — it carries a stable unique
            // KernelId (the worker-side module-cache key) plus the set of workers that
            // already received and compiled this specific kernel and don't need it
            // re-sent. Different kernels get distinct entries (and distinct ids) so
            // multi-kernel pipelines (ML inference) don't thrash the worker module cache.
            //
            // Surfaced 2026-05-04 by Data's StyleMosaic Wasm 10+ minute hang at rc.16:
            // ~100 dispatches × ~6 alternating kernel types × 8 workers = ~4800 worker-
            // side Wasm module re-compiles (50-100ms each) when the prior single-set
            // tracker was being cleared on every kernel switch. Now each (worker, kernel)
            // pair compiles once and reuses for the lifetime of the worker.
            // Unique + stable per distinct kernel (keyed by wasmBytes ref). Replaces the old
            // RuntimeHelpers.GetHashCode(wasmBytes) id: that identity hash RECYCLES under GC and
            // let two live kernels collide on a single worker-side module slot, so a worker could
            // run a stomped/stale module -> silent large-sort corruption under full-sweep churn.
            // A monotonic id cannot collide; see _nextKernelId.
            var kernelCacheEntry = GetKernelCacheEntry(wasmBytes);
            int kernelId = kernelCacheEntry.KernelId;

            // Module-cache flush decision (bounds persistent-worker _modulesById accumulation; Tuvok
            // trace 2026-06-14). ONLY on a fresh default-pool accelerator's FIRST dispatch (tracking
            // empty ⇒ safe to drop all cached modules; this dispatch re-sends its kernel). When set,
            // every worker message below carries clearModuleCache=true; the worker drops its caches then
            // recompiles from the wasmBytes it's re-sent here. Sequential-accelerator assumption (like the
            // rest of the shared pool). Short workloads never cross the threshold ⇒ never flush ⇒ stay warm.
            bool clearCacheThisDispatch = false;
            if (_useSharedPool && !_firstDispatchDone)
            {
                _firstDispatchDone = true;
                int flushThreshold = WasmBackend.ModuleCacheFlushThreshold;
                if (flushThreshold > 0)
                {
                    lock (s_sharedMemoryLock)
                    {
                        if (_nextKernelId - s_lastFlushKernelId >= flushThreshold)
                        {
                            clearCacheThisDispatch = true;
                            s_lastFlushKernelId = _nextKernelId;
                            // every entry recorded before this flush (any accelerator) must re-send its module
                            Interlocked.Increment(ref s_moduleFlushEpoch);
                        }
                    }
                    if (clearCacheThisDispatch && WasmBackend.VerboseLogging)
                        WasmBackend.Log($"[Wasm-MODFLUSH] disp={dispNum} clearing worker module caches at kernels={_nextKernelId} (threshold={flushThreshold})");
                }
            }

            // this dispatch's own flush (above) dropped the module on every worker it messages: re-send it
            if (clearCacheThisDispatch) kernelCacheEntry = GetKernelCacheEntry(wasmBytes);

            if (WasmDispatchProfile.Enabled) profT = WasmDispatchProfile.Add(ref WasmDispatchProfile.AcquireTicks, profT);
            var tasks = new List<Task>();
            long barrierStart = barrierKey != null ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            bool coldWorker = false; // a worker compiles the module in this dispatch: its time says nothing about the next one

            if (hasBarriers)
            {
                // Barrier dispatch: each worker gets its threadId (0..groupSize-1)
                // All workers process the same groups sequentially.
                for (int w = 0; w < workerCount; w++)
                {
                    var worker = workers[w];
                    var tcs = new TaskCompletionSource();
                    RegisterTcs(tcs);

                    // Persistent handlers (Hypothesis #1, 2026-04-26): install OnMessage +
                    // OnError ONCE per worker, then update the per-worker state's CurrentTcs
                    // each dispatch. Eliminates the per-dispatch attach/detach churn that
                    // accumulated V8 deopt over hundreds of phases of RadixSortRepeatedResortTest.
                    EnsurePersistentHandlers(worker);
                    var handlerState = _workerHandlers[worker];
                    handlerState.CurrentTcs = tcs;
                    handlerState.WorkerIdx = w;
                    handlerState.DispNum = dispNum;
                    handlerState.HasBarriers = hasBarriers;
                    handlerState.Cost = null;
                    handlerState.ScratchBase = scratchBase;
                    handlerState.SharedMemBase = sharedMemBase;
                    handlerState.FenceSlot = fenceSlot;
                    handlerState.GroupSize = groupSize;
                    handlerState.ScratchPerThread = scratchPerThread;
                    handlerState.TotalItems = totalItems;
                    handlerState.WorkerCount = workerCount;
                    handlerState.ViewLayoutDiag = _lastViewLayoutDiag;
                    handlerState.KernelName = compiledKernel.EntryPoint?.Name ?? "<unknown>";

                    // Send fiber range to worker.
                    // Fiber dispatch: each worker handles a contiguous range of threads.
                    int fibersPerWorker = (groupSize + workerCount - 1) / workerCount;
                    int threadStart = w * fibersPerWorker;
                    int threadEnd = Math.Min(threadStart + fibersPerWorker, groupSize);
                    // Per-worker spin-yield save/restore buffer (16 bytes).
                    // Layout: [yieldFlag, savedG, savedPhase, savedGen]. The dispatcher
                    // uses this to persist its position when it yields back to JS so the
                    // re-dispatch can resume the spin loop where it left off.
                    int yieldStateAddr = yieldStateRegionBase + w * 16;

                    bool firstTimeOnWorker = kernelCacheEntry.Workers.Add(worker);
                    coldWorker |= firstTimeOnWorker || clearCacheThisDispatch;
                    PostToWorker(worker, true, compiledKernel.HasSimdKernel, workerArgs.Length, firstTimeOnWorker ? wasmBytes : null, kernelId,
                        clearCacheThisDispatch, wasmMemory, threadStart, threadEnd, yieldStateAddr, workerParams, workerArgsJoined);

                    tasks.Add(tcs.Task);
                }
            }
            else
            {
                // Non-barrier: flat item distribution
                int itemsPerWorker = totalItems / workerCount;
                int remainder = totalItems % workerCount;
                var cost = new DispatchCost { KernelId = costKey, Items = totalItems, Left = workerCount };

                for (int w = 0; w < workerCount; w++)
                {
                    var worker = workers[w];
                    int startIdx = w * itemsPerWorker + Math.Min(w, remainder);
                    int endIdx = startIdx + itemsPerWorker + (w < remainder ? 1 : 0);
                    int myScratch = scratchBase + w * scratchPerThread; // per-worker scratch

                    var tcs = new TaskCompletionSource();
                    RegisterTcs(tcs);

                    EnsurePersistentHandlers(worker);
                    var handlerState = _workerHandlers[worker];
                    handlerState.CurrentTcs = tcs;
                    handlerState.WorkerIdx = w;
                    handlerState.DispNum = dispNum;
                    handlerState.HasBarriers = hasBarriers;
                    handlerState.Cost = cost;
                    handlerState.ScratchBase = scratchBase;
                    handlerState.SharedMemBase = sharedMemBase;
                    handlerState.FenceSlot = fenceSlot;
                    handlerState.GroupSize = groupSize;
                    handlerState.ScratchPerThread = scratchPerThread;
                    handlerState.TotalItems = totalItems;
                    handlerState.WorkerCount = workerCount;
                    handlerState.ViewLayoutDiag = _lastViewLayoutDiag;
                    handlerState.KernelName = compiledKernel.EntryPoint?.Name ?? "<unknown>";

                    bool firstTimeOnWorker = kernelCacheEntry.Workers.Add(worker);
                    PostToWorker(worker, false, compiledKernel.HasSimdKernel, workerArgs.Length, firstTimeOnWorker ? wasmBytes : null, kernelId,
                        clearCacheThisDispatch, wasmMemory, startIdx, endIdx, myScratch, workerParams, workerArgsJoined);

                    tasks.Add(tcs.Task);
                }
            }

            // Wait for all workers to complete — but fast-fault on the FIRST worker
            // exception, AND watchdog timeout to catch infinite-loop kernels.
            //
            // (1) Fast-fault: `Task.WhenAll(tasks)` waits for ALL tasks before throwing
            // the first exception, so a single worker trap (kernel OOB, divide-by-zero)
            // hangs the dispatch waiting for OTHER workers that may also be blocked or
            // never post back. Drain via WhenAny and surface the first fault immediately.
            // Surfaced 2026-05-04 by Data's StyleMosaic Wasm 10+ minute hang at rc.16:
            // worker 2 hit a kernel OOB at dispatch 176; dispatcher waited 10 min
            // (PMT timeout) instead of 20s actionable.
            //
            // (2) Watchdog: if a kernel infinite-loops (no error, no post-back), the
            // worker TCS never resolves and Task.WhenAny blocks forever. Add a per-
            // dispatch watchdog timeout (default 120s, configurable via
            // `WasmDispatchWatchdogSeconds`) so the test fails actionably instead of
            // hitting the outer harness timeout. Default chosen large enough that
            // legitimately-slow kernels (large Conv2D on Wasm) complete in time, but
            // small enough that a hang surfaces in 2 min vs 10+ min.
            if (WasmDispatchProfile.Enabled) profT = WasmDispatchProfile.Add(ref WasmDispatchProfile.PostTicks, profT);
            {
                var remaining = new List<Task>(tasks);
                int watchdogMs = WasmDispatchWatchdogSeconds * 1000;
                while (remaining.Count > 0)
                {
                    Task done;
                    if (watchdogMs > 0)
                    {
                        // One no-progress window per wait, CANCELLED as soon as the wait ends. An uncancelled
                        // Task.Delay stays a live timer for its full duration: a training loop of ~358K launches
                        // left one 120 s timer per worker completion pending (2026-09-28).
                        using var watchdogCts = new CancellationTokenSource();
                        var watchdog = Task.Delay(watchdogMs, watchdogCts.Token);
                        var first = await Task.WhenAny(Task.WhenAny(remaining), watchdog);
                        if (first != watchdog) watchdogCts.Cancel();
                        if (first == watchdog)
                        {
                            // Hit the watchdog. Surface a diagnostic hang error.
                            string hangDiag = $"[Wasm] Dispatcher hang watchdog fired after {WasmDispatchWatchdogSeconds}s. " +
                                $"kernel={(compiledKernel.EntryPoint?.Name ?? "<unknown>")} disp={dispNum} " +
                                $"workersCompleted={tasks.Count - remaining.Count}/{tasks.Count} " +
                                $"items={totalItems} workerCount={workerCount} hasBarriers={hasBarriers}. " +
                                $"Likely infinite-loop kernel or worker that never posted back. Set " +
                                $"WasmAccelerator.WasmDispatchWatchdogSeconds higher if this is a legitimately-slow kernel.";
                            throw new TimeoutException(hangDiag);
                        }
                        done = await ((Task<Task>)first); // unwrap WhenAny's inner task
                    }
                    else
                    {
                        done = await Task.WhenAny(remaining);
                    }
                    remaining.Remove(done);
                    if (done.IsFaulted)
                    {
                        var ex = done.Exception?.InnerException ?? done.Exception;
                        if (ex != null) throw ex;
                    }
                }
            }

            if (barrierKey != null && !coldWorker)
                LearnBarrierTime(barrierKey.Value, workerCount == 1,
                    (System.Diagnostics.Stopwatch.GetTimestamp() - barrierStart) * 1000.0 / System.Diagnostics.Stopwatch.Frequency);
            if (WasmDispatchProfile.Enabled) profT = WasmDispatchProfile.Add(ref WasmDispatchProfile.WaitTicks, profT);
            // Debug: dump first 4 bytes of each buffer in Wasm memory after kernel.
            // Gate the JS interop loop behind VerboseLogging too — the per-buffer typed
            // array allocations cost real time even when the log message is suppressed.
            if (WasmBackend.VerboseLogging
                && dispNum >= 1 && dispNum <= 6)
            {
                for (int bi = 0; bi < bufferInfos.Count; bi++)
                {
                    int off = bufferOffsets[bi];
                    int bufLen = (int)bufferInfos[bi].buffer.LengthInBytes;
                    int dumpLen = Math.Min(bufLen, 16); // first 4 ints
                    if (dumpLen <= 0) continue;
                    using var rawView = new Uint8Array(memoryBuffer, off, dumpLen);
                    var rawBytes = rawView.ReadBytes();
                    string vals = "";
                    for (int j = 0; j + 3 < rawBytes.Length; j += 4)
                        vals += (j > 0 ? "," : "") + BitConverter.ToInt32(rawBytes, j);
                    _dispatchLog += $"|D{dispNum}B{bi}=[{vals}]";
                }
            }

            // Copy results back from Wasm linear memory to individual buffers.
            // Only the used SubView range is copied back (matching copy-in).
            //
            // FIX for the 2026-05-03 Wasm copy-OUT race
            // (per _DevComms/SpawnDev.ILGPU/geordi-to-team-wasm-copy-out-race-2026-05-03.md):
            // skip copy-OUT for buffers whose `HostWriteCounter` advanced during the
            // in-flight dispatch. A counter advance means the host called
            // CopyFromCPU / CopyFromJS / CopyFromHost on that buffer between copy-IN
            // and copy-OUT — its SharedBuffer now holds the host's NEW data, and our
            // copy-OUT (which would write back the kernel's wasmMemory contents from
            // BEFORE the host write) would clobber it.
            //
            // Trace-coverage-independent: works for every kernel shape including
            // RadixSort multi-pass + barrier kernels. The host-write counter is
            // bumped on every host-side write path on `WasmMemoryBuffer`, so any
            // intervening write is detected without per-kernel write tracking.
            if (EnableBufferResidency)
            {
                // Deferred copy-out (WasmResidency): the ranges stay in the linear memory, dirty, until something
                // needs them in their buffers; the next dispatch using them at the same place skips its copy-in.
                // The same buffers the immediate copy-out skipped are not held: a host write during the dispatch
                // (HostWriteCounter advanced) or a copy-in from a host-write snapshot.
                int count = bufferInfos.Count;
                var heldBuffers = new WasmMemoryBuffer[count];
                var heldRanges = new (int Source, int Offset, int Length)[count];
                var heldHwc = new int[count];
                var notHeld = new HashSet<int>();
                for (int i = 0; i < count; i++)
                {
                    var (buf, _) = bufferInfos[i];
                    var (rangeMin, rangeMax) = bufferRanges[i];
                    if (rangeMin == int.MaxValue) { rangeMin = 0; rangeMax = (int)buf.LengthInBytes; }
                    heldBuffers[i] = buf;
                    heldRanges[i] = (rangeMin, bufferOffsets[i], rangeMax - rangeMin);
                    heldHwc[i] = i < hostWriteSnapshot.Length ? hostWriteSnapshot[i] : buf.HostWriteCounter;
                    if ((i < hostWriteSnapshot.Length && buf.HostWriteCounter != hostWriteSnapshot[i])
                        || bufIndicesReadFromSnapshot.Contains(i))
                        notHeld.Add(i);
                }
                Residency.EndDispatch(heldBuffers, heldRanges, heldHwc, notHeld, cleanBuffers);
                if (WasmDispatchProfile.Enabled) WasmDispatchProfile.Add(ref WasmDispatchProfile.CopyOutTicks, profT);
                return;
            }

            int copyOutCount = 0;
            int copyOutSkipped = 0;
            for (int i = 0; i < bufferInfos.Count; i++)
            {
                var (buf, _) = bufferInfos[i];
                if (i < hostWriteSnapshot.Length && buf.HostWriteCounter != hostWriteSnapshot[i])
                {
                    copyOutSkipped++;
                    continue;
                }
                // Skip copy-OUT iff this buffer's copy-IN read from a queue-time
                // snapshot (host wrote between this dispatch's queue and run, so
                // SharedBuffer has data that's NEWER than what this dispatch
                // wanted — copy-OUT would write our snapshot data back, clobbering
                // the newer host write that subsequent dispatches need).
                // Trace-independent: doesn't rely on the codegen Store-target trace
                // to identify input-only buffers. Multi-pass kernels with no host
                // writes (RadixSort) never hit this skip — no snapshots are
                // materialized — so every dispatch's copy-OUT correctly persists
                // its kernel writes for the next pass.
                // (rc.16 RadixSort + host-write-race + ML weight reuse, 2026-05-05.)
                if (bufIndicesReadFromSnapshot.Contains(i))
                {
                    copyOutSkipped++;
                    continue;
                }
                int offset = bufferOffsets[i];
                var (rangeMin, rangeMax) = bufferRanges[i];
                if (rangeMin == int.MaxValue) { rangeMin = 0; rangeMax = (int)buf.LengthInBytes; }
                int rangeSize = rangeMax - rangeMin;

                using var srcView = new Uint8Array(memoryBuffer, offset, rangeSize);
                using var dstView = new Uint8Array(buf.RawSharedBuffer, rangeMin, rangeSize);
                dstView.JSRef!.CallVoid("set", srcView);
                copyOutCount++;
                // (Obsolete after the lazy-snapshot refactor: the prior eager
                // `_gpuWriteSeq` bump existed to invalidate cached pre-pass-1
                // snapshots when the kernel had GPU-written. The lazy snapshot
                // never caches across the pass-1 boundary in the first place —
                // multi-pass dispatches just read SharedBuffer post-copy-OUT —
                // so nothing here needs to fire. The trace-based gate is also
                // unnecessary; copy-OUT writes back identical bytes for
                // unwritten buffers and a real write for written ones.
                // (rc.16 RadixSort multi-pass + StyleMosaic perf, 2026-05-05.)
                // Read first 4 bytes from Wasm memory at this offset for debugging - a JS typed-array
                // round trip per written buffer per dispatch, so VerboseLogging only (it ran on every
                // dispatch until 2026-09-28; its only reader is a failure message in Tests21).
                if (WasmBackend.VerboseLogging && rangeSize >= 4)
                {
                    var debugSrc = new Uint8Array(memoryBuffer, offset, 4);
                    var debugBytes = debugSrc.ReadBytes();
                    debugSrc.Dispose();
                    int debugVal = BitConverter.ToInt32(debugBytes);
                    _lastImplicitIndexDebug += $" | wasmMem[{offset}]={debugVal}";
                }
            }
            _lastImplicitIndexDebug += $" | copyOut={copyOutCount}/{bufferInfos.Count} skip={copyOutSkipped} traceBufWrites={traceFoundAnyBufferWrite}";
            if (WasmDispatchProfile.Enabled) WasmDispatchProfile.Add(ref WasmDispatchProfile.CopyOutTicks, profT);
        }

        /// <summary>
        /// Worker script text per kernel SHAPE (barrier or flat, SIMD or not, argument count). The text holds
        /// no per-dispatch value: grid/layout numbers travel in the message as <c>d.p</c> and the kernel
        /// arguments as <c>d.a</c> (see <see cref="BuildWorkerParams"/>), so a worker compiles each shape once.
        /// </summary>
        /// <remarks>
        /// 🔴 The script used to embed every argument value, grid size and memory offset as source text, and
        /// the worker cached ONE compiled function keyed by that exact text - so any dispatch whose arguments
        /// or layout differed from the previous one (every step of a training loop that alternates kernels)
        /// compiled a new AsyncFunction from source inside the worker, on top of rebuilding the string here.
        /// </remarks>
        private static string GetWorkerScript(bool hasBarriers, bool hasSimd, int argCount)
            => s_workerScripts.GetOrAdd((hasBarriers, hasSimd && !hasBarriers, argCount),
                key => BuildWasmWorkerScript(key.Item1, key.Item2, key.Item3));

        private static readonly ConcurrentDictionary<(bool, bool, int), string> s_workerScripts = new();

        /// <summary>
        /// The per-dispatch numbers the worker script reads from <c>d.p</c>, in the order
        /// <see cref="BuildWasmWorkerScript"/> declares them.
        /// </summary>
        private static int[] BuildWorkerParams(
            bool hasBarriers, int gridDimX, int gridDimY, int scratchBase, int scratchPerThread,
            int sharedMemBase, int barrierBase, int fenceSlot, int groupSize, int numGroups,
            int realGroupDimX, int realGroupDimY, int dynamicSharedLength, int workerCount,
            int maxYieldIters, int zeroRegionSize)
            => hasBarriers
                ? new[] { numGroups, groupSize, gridDimX, gridDimY, scratchBase, scratchPerThread, sharedMemBase,
                          barrierBase, dynamicSharedLength, zeroRegionSize, workerCount, fenceSlot,
                          realGroupDimX, realGroupDimY, maxYieldIters }
                : new[] { gridDimX, gridDimY, groupSize, realGroupDimX, realGroupDimY, WasmBackend.KernelLoopInModule ? 1 : 0 };

        /// <summary>
        /// Builds the JS script that runs inside each Wasm worker, for one kernel SHAPE.
        /// For barrier kernels: worker receives { wasmBytes, memory, threadStart, threadEnd, yieldStateAddr, p, a }
        ///   and runs the in-Wasm phase dispatcher over its thread band.
        /// For non-barrier kernels: worker receives { wasmBytes, memory, startIdx, endIdx, myScratch, p, a }
        ///   and iterates over its assigned items with the same kernel signature (groupDimX=dimX, threadIdX=globalIdx).
        /// <c>d.a</c> holds the flat kernel arguments as the strings the host formatted them as (integers,
        /// G9/G17 floats, NaN/Infinity, and <c>123n</c> for 64-bit values); <c>cv</c> turns each into exactly
        /// the value the old inline source literal produced.
        /// </summary>
        private static string BuildWasmWorkerScript(bool hasBarriers, bool hasSimd, int argCount)
        {
            var sb = new System.Text.StringBuilder();
            sb.AppendLine("    const kernel = d._instance.exports.kernel;");
            // Wasm SIMD128 Stage-3a: when the module also exported a v128 `kernel_simd` (4 lanes/call;
            // emitted only for the f32 unit-stride elementwise class, which has no barriers), grab it so
            // the flat loop below can run it by-4 with a scalar tail. Never set for barrier kernels.
            if (hasSimd && !hasBarriers)
                sb.AppendLine("    const kernel_simd = d._instance.exports.kernel_simd;");
            sb.AppendLine("    const P = d.p;");
            sb.AppendLine("    const A = d.a;");
            sb.AppendLine("    const cv = (s) => s.endsWith('n') ? BigInt(s.slice(0, -1)) : Number(s);");
            var argNames = new System.Text.StringBuilder();
            for (int k = 0; k < argCount; k++)
            {
                sb.AppendLine($"    const a{k} = cv(A[{k}]);");
                argNames.Append(", a").Append(k);
            }
            string argList = argNames.ToString();
            sb.AppendLine();

            if (hasBarriers)
            {
                // Phase dispatcher: runs the thread/phase/group loop entirely in Wasm.
                // SPIN-YIELD LOOP (Variant C, Trip 2026-05-27): the dispatcher may return mid-spin when a phase
                // OR group barrier fails to advance within YIELD_SPIN_THRESHOLD iterations. yieldStateAddr[0]
                // is then 1 (phase) or 2 (group) and the spin position is saved to the per-worker yield buffer;
                // this wrapper re-invokes the dispatcher with resumeMode=1. JS-side `Atomics.wait(..., Infinity)`
                // parks the worker until the last-arriving worker calls `env.notify` after its gen bump
                // (tc39/ecma262 #3800: `while (load != target) wait(...)`). See WasmBackend.GeneratePhaseDispatcher.
                sb.AppendLine("    const numGroups = P[0], groupSize = P[1], gridDimX = P[2], gridDimY = P[3];");
                sb.AppendLine("    const scratchBase = P[4], scratchPerThread = P[5], sharedMemBase = P[6], barrierBase = P[7];");
                sb.AppendLine("    const dynamicSharedLength = P[8], zeroRegionSize = P[9], workerCount = P[10], fenceSlot = P[11];");
                sb.AppendLine("    const realGroupDimX = P[12], realGroupDimY = P[13], MAX_YIELD_ITERS = P[14];");
                sb.AppendLine("    const dispatcher = d._instance.exports.dispatcher;");
                sb.AppendLine("    const threadStart = d.threadStart;");
                sb.AppendLine("    const threadEnd = d.threadEnd;");
                sb.AppendLine("    const yieldStateAddr = d.yieldStateAddr;");
                // Verify memory is big enough before dispatching (yieldStateAddr + 16 is the upper bound).
                sb.AppendLine("    const memBytes = d.memory.buffer.byteLength;");
                sb.AppendLine("    const needed = yieldStateAddr + 16;");
                sb.AppendLine("    if (memBytes < needed) { self.postMessage({ done: false, error: 'MEM TOO SMALL: buffer=' + memBytes + ' needed=' + needed + ' fence=' + fenceSlot + ' scratch=' + scratchBase + '+' + scratchPerThread + '*' + groupSize + ' shared=' + sharedMemBase }); return; }");
                // i32 view over the SAB, for yieldFlag + Atomics.wait on the gen slots (aliasing intentional).
                sb.AppendLine("    const yMem32 = new Int32Array(d.memory.buffer);");
                sb.AppendLine("    const yieldFlagIdx = yieldStateAddr >>> 2;");
                // fenceSlot+4 = phase generation, fenceSlot+20 = group generation. The park below waits on the
                // slot matching the barrier we yielded at (yieldFlag).
                sb.AppendLine("    const genIdx = (fenceSlot + 4) >>> 2;");
                sb.AppendLine("    const groupGenIdx = (fenceSlot + 20) >>> 2;");
                sb.AppendLine("    let resumeMode = 0;");
                sb.AppendLine("    let yieldIters = 0;");
                sb.AppendLine("    while (true) {");
                sb.AppendLine("      try {");
                sb.AppendLine("        dispatcher(threadStart, threadEnd, numGroups, groupSize, gridDimX, gridDimY, scratchBase, scratchPerThread, sharedMemBase, barrierBase, dynamicSharedLength, zeroRegionSize, workerCount, fenceSlot, yieldStateAddr, resumeMode, realGroupDimX, realGroupDimY" + argList + ");");
                sb.AppendLine("      } catch(e) { self.postMessage({ done: false, error: 'Dispatcher trap: ' + e.message + ' memSize=' + d.memory.buffer.byteLength + ' yieldIters=' + yieldIters }); return; }");
                sb.AppendLine("      const yieldFlag = Atomics.load(yMem32, yieldFlagIdx);");
                sb.AppendLine("      if (yieldFlag === 0) break;");
                sb.AppendLine("      yieldIters++;");
                sb.AppendLine("      if (yieldIters >= MAX_YIELD_ITERS) { self.postMessage({ done: false, error: 'Dispatcher exceeded MAX_YIELD_ITERS=' + MAX_YIELD_ITERS }); return; }");
                // Variant C Step 3: Atomics.wait WITHOUT timeout; the return value is intentionally discarded -
                // the dispatcher's spin-on-re-entry re-checks the gen either way.
                sb.AppendLine("      const savedGen = yMem32[yieldFlagIdx + 3];");
                sb.AppendLine("      const waitGenIdx = (yieldFlag === 2) ? groupGenIdx : genIdx;");
                sb.AppendLine("      Atomics.wait(yMem32, waitGenIdx, savedGen);");
                sb.AppendLine("      resumeMode = 1;");
                sb.AppendLine("    }");
            }
            else
            {
                // Non-barrier kernel: flat item dispatch with per-worker scratch.
                sb.AppendLine("    const gridDimX = P[0], gridDimY = P[1], groupSize = P[2], realGroupDimX = P[3], realGroupDimY = P[4];");
                sb.AppendLine("    const startIdx = d.startIdx;");
                sb.AppendLine("    const endIdx = d.endIdx;");
                sb.AppendLine("    const myScratch = d.myScratch;");
                sb.AppendLine();
                // Trailing per-lane call args (same for scalar `kernel` and v128 `kernel_simd`): groupSize
                // (groupDimX) + realGroupDimX/Y so Grid.Idx and Group.Idx decompose correctly; the zeros are
                // sharedMemBase, barrierBase, dynamicSharedLen, phase.
                sb.AppendLine("    const kt0 = performance.now();"); // the loop's own time, for WorkersFor
                string callTail = ", gridDimX, gridDimY, myScratch, groupSize, i % groupSize, 0, 0, 0, 0, realGroupDimX, realGroupDimY" + argList;
                // the loop inside the module (WasmBackend.KernelLoopInModule); the thread index parameter carries the end
                sb.AppendLine("    const range = P[5] ? d._instance.exports.kernel_range : null;");
                sb.AppendLine($"    if (range) range(startIdx{callTail.Replace("i % groupSize", "endIdx")});");
                sb.AppendLine("    else {");
                if (hasSimd)
                {
                    // SIMD by-4 over this worker's own contiguous [startIdx,endIdx) range, then the scalar tail.
                    sb.AppendLine("    let i = startIdx;");
                    sb.AppendLine("    for (; i + 4 <= endIdx; i += 4) {");
                    sb.AppendLine($"      kernel_simd(i{callTail});");
                    sb.AppendLine("    }");
                    sb.AppendLine("    for (; i < endIdx; i++) {");
                    sb.AppendLine($"      kernel(i{callTail});");
                    sb.AppendLine("    }");
                }
                else
                {
                    sb.AppendLine("    for (let i = startIdx; i < endIdx; i++) {");
                    sb.AppendLine($"      kernel(i{callTail});");
                    sb.AppendLine("    }");
                }
                sb.AppendLine("    }");
            }

            sb.AppendLine();
            // A pipelined dispatch (d.deferDone) still has to copy its results out; the bootstrap posts done.
            if (!hasBarriers) sb.AppendLine("    d.kt = performance.now() - kt0;");
            sb.AppendLine("    if (!d.deferDone) self.postMessage({ done: true, kt: d.kt || 0 });");
            return sb.ToString();
        }

        /// <summary>
        /// TensorView-style body structs: emit flat view kernel args (offset, length, strides)
        /// before the struct-scratch arg so Wasm codegen can route GetField/LEA through view locals.
        /// </summary>
        [DynamicDependency(nameof(global::SpawnDev.ILGPU.BrowserTrimRoots.ViewMembers), typeof(global::SpawnDev.ILGPU.BrowserTrimRoots))]
        [UnconditionalSuppressMessage("Trimming", "IL2070", Justification = global::ILGPU.Util.TrimmingAnnotations.RootedViewMembers)]
        [UnconditionalSuppressMessage("Trimming", "IL2075", Justification = global::ILGPU.Util.TrimmingAnnotations.RootedViewMembers)]
        private void AddBodyStructExpandedViewWasmArgs(
            object structArg,
            int argsIndex,
            int paramIdx,
            List<WasmParamInfo> paramInfos,
            WasmCompiledKernel compiledKernel,
            List<(bool isBuffer, WasmMemoryBuffer? buffer, int length, int stride, int stride2, object? value, int[]? extents)> wasmArgs,
            Dictionary<WasmMemoryBuffer, int> uniqueBuffers,
            List<(WasmMemoryBuffer buffer, int byteOffset)> bufferInfos,
            List<(int minByte, int maxByte)> bufferRanges,
            List<int> viewBufferIdx,
            List<int> viewSubOffsets,
            List<int> viewElemSizes,
            HashSet<int> writtenBufferIndices,
            int dispNum)
        {
            var views = new List<IArrayView>();
            CollectArrayViewsFromStruct(structArg, views);
            foreach (var iav in views)
            {
                var wasmBuf = iav.Buffer as WasmMemoryBuffer;
                if (wasmBuf == null)
                {
                    wasmArgs.Add((false, null, 0, 0, 0, 0, null));
                    continue;
                }

                if (!uniqueBuffers.TryGetValue(wasmBuf, out int bufIdx))
                {
                    bufIdx = bufferInfos.Count;
                    uniqueBuffers[wasmBuf] = bufIdx;
                    bufferInfos.Add((wasmBuf, 0));
                    bufferRanges.Add((0, (int)wasmBuf.LengthInBytes));
                }

                viewBufferIdx.Add(bufIdx);

                int irParamIdx = paramIdx + compiledKernel.IrUserParamIndexOffset;
                if (compiledKernel.WrittenParamIndices.Contains(irParamIdx))
                    writtenBufferIndices.Add(bufIdx);

                int viewElemSizeForLength = wasmBuf.ElementSize;
                int subViewByteOffset = 0;
                try
                {
                    var viewType = iav.GetType();
                    var baseProp = viewType.GetProperty("BaseView");
                    object viewObj = baseProp != null ? baseProp.GetValue(iav)! : iav;
                    var viewGenericType = viewObj.GetType();
                    if (viewGenericType.IsGenericType)
                    {
                        var elemType = viewGenericType.GetGenericArguments()[0];
                        int actualSize = global::ILGPU.Interop.SizeOf(elemType);
                        if (actualSize > 0)
                            viewElemSizeForLength = actualSize;
                    }

                    var indexProp = viewObj.GetType().GetProperty("Index",
                        BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
                    // IndexInBytes counts bits: a packed 4-bit view's element offset is half that many bytes
                    if (viewObj is IContiguousArrayView contiguousView)
                        subViewByteOffset = (int)contiguousView.IndexInBytes;
                    else if (indexProp?.GetValue(viewObj) is long longIdx)
                        subViewByteOffset = (int)(longIdx * viewElemSizeForLength);
                }
                catch { }

                viewSubOffsets.Add(subViewByteOffset);
                viewElemSizes.Add(viewElemSizeForLength);

                int stride = 1;
                int stride2 = 0;
                var argType = iav.GetType();
                var argCache = _strideCache.GetOrAdd(argType, t => new StrideReflectionCache
                {
                    StrideProp = t.GetProperty("Stride"),
                });
                if (argCache.StrideProp != null)
                {
                    var strideObj = argCache.StrideProp.GetValue(iav);
                    if (strideObj != null)
                    {
                        var strideType = strideObj.GetType();
                        if (argCache.YStrideProp == null && argCache.XStrideProp == null)
                        {
                            argCache.YStrideProp = strideType.GetProperty("YStride");
                            argCache.XStrideProp = strideType.GetProperty("XStride");
                            argCache.ZStrideProp = strideType.GetProperty("ZStride");
                        }

                        if (argCache.YStrideProp != null)
                            stride = (int)argCache.YStrideProp.GetValue(strideObj)!;
                        else if (argCache.XStrideProp != null)
                            stride = (int)argCache.XStrideProp.GetValue(strideObj)!;

                        if (argCache.ZStrideProp != null)
                            stride2 = (int)argCache.ZStrideProp.GetValue(strideObj)!;
                    }
                }

                if (WasmBackend.VerboseLogging)
                    WasmBackend.Log($"[Wasm] BodyStruct expanded view arg[{argsIndex}]: length={iav.Length}, stride={stride}, stride2={stride2}");
                wasmArgs.Add((true, wasmBuf, (int)iav.Length, stride, stride2, null, null));
            }
        }

        /// <summary>
        /// Recursively scans a struct for IArrayView fields and adds their
        /// buffers to the buffer collection (for copy-in/copy-out and NativePtr patching).
        /// </summary>
        [UnconditionalSuppressMessage("Trimming", "IL2075", Justification = global::ILGPU.Util.TrimmingAnnotations.StructureLayout)]
        private static void ExtractBuffersFromStruct(
            object structValue,
            Dictionary<WasmMemoryBuffer, int> uniqueBuffers,
            List<(WasmMemoryBuffer buffer, int byteOffset)> bufferInfos,
            List<(int minByte, int maxByte)>? bufferRanges = null)
        {
            try
            {
                var type = structValue.GetType();
                var fields = type.GetFields(
                    BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
                _lastImplicitIndexDebug += $" | ExtractBuf: type={type.Name}, fields={fields.Length}";
                foreach (var field in fields)
                {
                    object? val;
                    try { val = field.GetValue(structValue); }
                    catch (Exception ex) { WasmBackend.Log($"[Wasm] ExtractBuffers: field '{field.Name}' get failed: {ex.Message}"); continue; }
                    if (val == null) continue;
                    _lastImplicitIndexDebug += $" | field='{field.Name}' type={val.GetType().Name} isView={val is IArrayView}";

                    if (val is IArrayView iav)
                    {
                        var wasmBuf = iav.Buffer as WasmMemoryBuffer;
                        _lastImplicitIndexDebug += $" | buf={wasmBuf?.GetType().Name ?? "null"} len={iav.Length} inDict={wasmBuf != null && uniqueBuffers.ContainsKey(wasmBuf)}";
                        if (wasmBuf != null)
                        {
                            // Struct-embedded views use FULL buffer range for safety.
                            // Extracting SubView ranges from structs breaks RadixSort's
                            // ViewSourceSequencer (struct with ArrayView1D) — the range
                            // extraction doesn't account for how the struct's view may be
                            // reinterpreted across multi-pass dispatches.
                            if (!uniqueBuffers.ContainsKey(wasmBuf))
                            {
                                int bufIdx = bufferInfos.Count;
                                uniqueBuffers[wasmBuf] = bufIdx;
                                bufferInfos.Add((wasmBuf, 0));
                                bufferRanges?.Add((0, (int)wasmBuf.LengthInBytes));
                                _lastImplicitIndexDebug += $" | ADDED buf#{bufIdx} range=[0,{wasmBuf.LengthInBytes}) (full/struct)";
                            }
                            else if (bufferRanges != null)
                            {
                                // Buffer already known — expand to full range
                                int bufIdx = uniqueBuffers[wasmBuf];
                                bufferRanges[bufIdx] = (0, (int)wasmBuf.LengthInBytes);
                            }
                        }
                    }
                    else if (val.GetType().IsValueType && !val.GetType().IsPrimitive && !val.GetType().IsEnum)
                    {
                        ExtractBuffersFromStruct(val, uniqueBuffers, bufferInfos, bufferRanges);
                    }
                }
            }
            catch (Exception ex)
            {
                WasmBackend.Log($"[Wasm-CRITICAL] ExtractBuffersFromStruct FAILED: {ex.GetType().Name}: {ex.Message}");
            }
        }

        /// <summary>
        /// Patches ArrayView pointer fields inside a serialized struct.
        /// Scans the struct's fields for IArrayView instances and writes the correct
        /// Wasm buffer offset at the view's NativePtr position in the serialized bytes.
        /// </summary>
        [DynamicDependency(nameof(global::SpawnDev.ILGPU.BrowserTrimRoots.ViewMembers), typeof(global::SpawnDev.ILGPU.BrowserTrimRoots))]
        [UnconditionalSuppressMessage("Trimming", "IL2075", Justification = global::ILGPU.Util.TrimmingAnnotations.RootedViewMembers)]
        private static void PatchViewPointersInStruct(
            object structValue,
            byte[] bytes,
            List<(WasmMemoryBuffer buffer, int byteOffset)> bufferInfos,
            List<int> bufferOffsets,
            List<int> viewSubOffsets,
            List<int> viewBufferIdx)
        {
            try
            {
                // Find ALL IArrayView fields in the struct (including nested)
                var viewFields = new List<(IArrayView view, int bytePos)>();
                FindViewFieldsInStruct(structValue, structValue.GetType(), 0, viewFields);

                foreach (var (view, bytePos) in viewFields)
                {
                    var wasmBuf = view.Buffer as WasmMemoryBuffer;
                    if (wasmBuf == null || bytePos + 4 > bytes.Length) continue;

                    // Find this buffer's Wasm offset
                    for (int bi = 0; bi < bufferInfos.Count; bi++)
                    {
                        if (bufferInfos[bi].buffer == wasmBuf)
                        {
                            int wasmOffset = bufferOffsets[bi];

                            // Get SubView byte offset
                            int subOffset = 0;
                            try
                            {
                                var baseProp = view.GetType().GetProperty("BaseView");
                                object viewObj = baseProp != null ? baseProp.GetValue(view)! : view;
                                var indexProp = viewObj.GetType().GetProperty("Index",
                                    BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
                                if (indexProp?.GetValue(viewObj) is long idx)
                                    subOffset = (int)(idx * GetViewElementSizeBytes(view));
                            }
                            catch { }

                            int correctPtr = wasmOffset + subOffset;
                            BitConverter.TryWriteBytes(bytes.AsSpan(bytePos), correctPtr);
                            break;
                        }
                    }
                }
            }
            catch (Exception ex)
            {
                WasmBackend.Log($"[Wasm-CRITICAL] PatchViewPointersInStruct FAILED: {ex.GetType().Name}: {ex.Message}");
            }
        }

        /// <summary>
        /// Element size for SubView byte-offset math. Uses the view's generic element
        /// type, not <see cref="MemoryBuffer.ElementSize"/> (can disagree after Cast).
        /// </summary>
        [DynamicDependency(nameof(global::SpawnDev.ILGPU.BrowserTrimRoots.ViewMembers), typeof(global::SpawnDev.ILGPU.BrowserTrimRoots))]
        [UnconditionalSuppressMessage("Trimming", "IL2075", Justification = global::ILGPU.Util.TrimmingAnnotations.RootedViewMembers)]
        private static int GetViewElementSizeBytes(IArrayView view)
        {
            int elemSize = view.Buffer.ElementSize;
            try
            {
                var viewType = view.GetType();
                var baseProp = viewType.GetProperty("BaseView");
                object viewObj = baseProp != null ? baseProp.GetValue(view)! : view;
                var genericType = viewObj.GetType();
                if (genericType.IsGenericType)
                {
                    int actualSize = global::ILGPU.Interop.SizeOf(genericType.GetGenericArguments()[0]);
                    if (actualSize > 0)
                        return actualSize;
                }
            }
            catch { }
            return elemSize;
        }

        [UnconditionalSuppressMessage("Trimming", "IL2070", Justification = global::ILGPU.Util.TrimmingAnnotations.StructureLayout)]
        private static void FindViewFieldsInStruct(
            object obj, Type type, int baseOffset,
            List<(IArrayView view, int bytePos)> results)
        {
            // Use Unsafe.SizeOf via ILGPU's Interop to get the struct size
            int runningOffset = baseOffset;
            var fields = type.GetFields(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);

            foreach (var field in fields)
            {
                object? val;
                try { val = field.GetValue(obj); }
                catch { runningOffset += IntPtr.Size; continue; }
                if (val == null) { runningOffset += IntPtr.Size; continue; }

                if (val is IArrayView iav)
                {
                    // The NativePtr is at the start of the ArrayView's memory layout
                    results.Add((iav, runningOffset));
                    runningOffset += global::ILGPU.Interop.SizeOf(field.FieldType);
                }
                else if (val.GetType().IsValueType && !val.GetType().IsPrimitive && !val.GetType().IsEnum)
                {
                    // Recurse into nested struct
                    FindViewFieldsInStruct(val, field.FieldType, runningOffset, results);
                    runningOffset += global::ILGPU.Interop.SizeOf(field.FieldType);
                }
                else
                {
                    try { runningOffset += System.Runtime.InteropServices.Marshal.SizeOf(field.FieldType); }
                    catch { runningOffset += IntPtr.Size; }
                }
            }
        }

        [DynamicDependency(nameof(global::SpawnDev.ILGPU.BrowserTrimRoots.ViewMembers), typeof(global::SpawnDev.ILGPU.BrowserTrimRoots))]
        [UnconditionalSuppressMessage("Trimming", "IL2075", Justification = global::ILGPU.Util.TrimmingAnnotations.RootedViewMembers)]
        private static void WriteViewPtrToStructBytes(
            byte[] bytes,
            int fieldOffset,
            int fieldSize,
            IArrayView? fieldVal,
            Dictionary<WasmMemoryBuffer, int> uniqueBuffers,
            List<int> bufferOffsets)
        {
            if (fieldVal is IArrayView iavInner)
            {
                var wasmBuf = iavInner.Buffer as WasmMemoryBuffer;
                if (wasmBuf != null && uniqueBuffers.TryGetValue(wasmBuf, out int bufIdxInner))
                {
                    int wasmOffset = bufferOffsets[bufIdxInner];
                    int subOffset = 0;
                    try
                    {
                        var viewType = fieldVal.GetType();
                        var baseProp = viewType.GetProperty("BaseView");
                        object viewObj = baseProp != null ? baseProp.GetValue(fieldVal)! : fieldVal;
                        var indexProp = viewObj.GetType().GetProperty("Index",
                            BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
                        if (indexProp?.GetValue(viewObj) is long idx)
                            subOffset = (int)(idx * GetViewElementSizeBytes(iavInner));
                    }
                    catch { }

                    long ptr = wasmOffset + subOffset;
                    if (fieldSize >= 8)
                        BitConverter.TryWriteBytes(bytes.AsSpan(fieldOffset, 8), ptr);
                    else
                        BitConverter.TryWriteBytes(bytes.AsSpan(fieldOffset, Math.Min(4, fieldSize)), (int)ptr);
                    return;
                }
            }

            if (fieldSize >= 8)
                BitConverter.TryWriteBytes(bytes.AsSpan(fieldOffset, 8), 0L);
            else
                BitConverter.TryWriteBytes(bytes.AsSpan(fieldOffset, Math.Min(4, fieldSize)), 0);
        }

        /// <summary>
        /// Depth-first collection of every <see cref="IArrayView"/> in a struct, in
        /// declaration order. Used to patch IR view-pointer slots after a CLR blit.
        /// </summary>
        [UnconditionalSuppressMessage("Trimming", "IL2075", Justification = global::ILGPU.Util.TrimmingAnnotations.StructureLayout)]
        private static void CollectArrayViewsFromStruct(object structValue, List<IArrayView> results)
        {
            var fields = structValue.GetType().GetFields(
                BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);

            foreach (var field in fields)
            {
                object? val;
                try { val = field.GetValue(structValue); }
                catch { continue; }
                if (val == null) continue;

                if (val is IArrayView iav)
                {
                    results.Add(iav);
                }
                else if (val.GetType().IsValueType && !val.GetType().IsPrimitive && !val.GetType().IsEnum)
                {
                    CollectArrayViewsFromStruct(val, results);
                }
            }
        }

        /// <summary>
        /// Recursively flattens a CLR struct into a list of leaf values (depth-first).
        /// The order matches ILGPU's IR StructureType flattening, since both process
        /// fields in declaration order.
        ///
        /// For IArrayView fields: adds the view itself (for view pointer patching).
        /// For primitive fields: adds the boxed primitive value.
        /// For nested structs: recurses depth-first.
        /// </summary>
        [DynamicDependency(nameof(global::SpawnDev.ILGPU.BrowserTrimRoots.ViewMembers), typeof(global::SpawnDev.ILGPU.BrowserTrimRoots))]
        [UnconditionalSuppressMessage("Trimming", "IL2075", Justification = global::ILGPU.Util.TrimmingAnnotations.RootedViewMembers)]
        private static void FlattenCLRStruct(object structValue, List<object> result)
        {
            var type = structValue.GetType();
            var fields = type.GetFields(
                BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);

            foreach (var field in fields)
            {
                object? val;
                try { val = field.GetValue(structValue); }
                catch { result.Add(0); continue; }
                if (val == null) { result.Add(0); continue; }

                if (val is IArrayView)
                {
                    // ILGPU's IR represents ArrayView as a single AddressSpaceType (just
                    // the pointer). The view's Index and Length are NOT separate fields in
                    // the IR struct. So we add only the view itself for ptr patching.
                    //
                    // For ArrayView1D<T, TStride>, the IR also includes Extent and Stride
                    // as separate fields (from the wrapper struct, not from ArrayView<T>).
                    // We add those by recursing into the ArrayView1D's non-BaseView fields.
                    var viewType = val.GetType();
                    var baseProp = viewType.GetProperty("BaseView");

                    // The view pointer (maps to AddressSpaceType in IR)
                    object baseView = baseProp != null ? baseProp.GetValue(val)! : val;
                    result.Add(baseView is IArrayView ? baseView : val);

                    // If ArrayView1D: add Extent and Stride (NOT Index/Length — those
                    // are internal to ArrayView<T> and not in the IR struct)
                    if (baseProp != null)
                    {
                        // Extent (LongIndex1D → flattens to Int64)
                        var extentProp = viewType.GetProperty("Extent");
                        if (extentProp != null)
                        {
                            var extent = extentProp.GetValue(val);
                            if (extent != null)
                                FlattenCLRStruct(extent, result);
                        }

                        // Stride (e.g., Stride1D.Dense → flattens to its internal fields)
                        var strideProp = viewType.GetProperty("Stride");
                        if (strideProp != null)
                        {
                            var stride = strideProp.GetValue(val);
                            if (stride != null)
                            {
                                if (stride.GetType().IsPrimitive)
                                {
                                    result.Add(stride);
                                }
                                else
                                {
                                    int beforeStride = result.Count;
                                    FlattenCLRStruct(stride, result);
                                    // Empty structs (like Dense) have no instance fields.
                                    // ILGPU adds an Int8 padding field for them.
                                    if (result.Count == beforeStride)
                                        result.Add((byte)0);
                                }
                            }
                        }
                    }
                }
                else if (val.GetType().IsPrimitive || val.GetType().IsEnum)
                {
                    result.Add(val);
                }
                else if (val.GetType().IsValueType)
                {
                    // Nested struct: recurse
                    int beforeCount = result.Count;
                    FlattenCLRStruct(val, result);
                    // If the struct had no fields (like Stride1D.Dense which has only
                    // computed properties), ILGPU adds an Int8 padding field.
                    // Emit a default 0 to match.
                    if (result.Count == beforeCount)
                        result.Add((byte)0);
                }
                else
                {
                    result.Add(val);
                }
            }
        }

        /// <summary>
        /// The JS token for an integer-like scalar spliced into the worker's kernel call. <c>object.ToString()</c> was used
        /// for every remaining primitive, which is wrong for two of them: a <c>bool</c> became <c>True</c>/<c>False</c> (not a
        /// JS number - the kernel read false for true, found 2026-10-01 by BoolScalarParam_TrueAndFalse_Arrive) and a
        /// <c>char</c> became the character itself. Both are integers to the kernel (Int1 / Int16 -> i32).
        /// </summary>
        private static string WasmScalarToken(object? value) => value switch
        {
            null => "0",
            bool b => b ? "1" : "0",
            char c => ((int)c).ToString(System.Globalization.CultureInfo.InvariantCulture),
            IFormattable f => f.ToString(null, System.Globalization.CultureInfo.InvariantCulture),
            _ => value.ToString() ?? "0",
        };

        /// <summary>
        /// Writes a primitive value to a byte array at the specified offset.
        /// </summary>
        private static void WritePrimitiveToBytes(byte[] bytes, int offset, object value, byte wasmType, int size)
        {
            if (offset + size > bytes.Length) return;
            try
            {
                switch (wasmType)
                {
                    case WasmOpCodes.I32:
                        int i32Val = value switch
                        {
                            int i => i,
                            uint u => (int)u,
                            short s => s,
                            ushort us => us,
                            byte b => b,
                            sbyte sb => sb,
                            bool bl => bl ? 1 : 0,
                            _ => Convert.ToInt32(value)
                        };
                        BitConverter.TryWriteBytes(bytes.AsSpan(offset), i32Val);
                        break;
                    case WasmOpCodes.I64:
                        long i64Val = value switch
                        {
                            long l => l,
                            ulong ul => (long)ul,
                            int i => i,
                            uint u => u,
                            _ => Convert.ToInt64(value)
                        };
                        BitConverter.TryWriteBytes(bytes.AsSpan(offset), i64Val);
                        break;
                    case WasmOpCodes.F32:
                        float f32Val = value switch
                        {
                            float f => f,
                            _ => Convert.ToSingle(value)
                        };
                        BitConverter.TryWriteBytes(bytes.AsSpan(offset), f32Val);
                        break;
                    case WasmOpCodes.F64:
                        double f64Val = value switch
                        {
                            double d => d,
                            float f => f,
                            _ => Convert.ToDouble(value)
                        };
                        BitConverter.TryWriteBytes(bytes.AsSpan(offset), f64Val);
                        break;
                }
            }
            catch { }
        }

        #endregion

        #region Memory Management

        /// <inheritdoc/>
        protected override MemoryBuffer AllocateRawInternal(long length, int elementSize, int bitsPerElement)
        {
            return new WasmMemoryBuffer(this, length, elementSize, bitsPerElement);
        }

        /// <summary>
        /// Always throws: a synchronous wait is not possible on the single Blazor thread. Use
        /// <c>await SynchronizeAsync()</c> to wait for pending dispatches.
        /// </summary>
        /// <exception cref="NotSupportedException">Always.</exception>
        protected override void SynchronizeInternal() =>
            // Synchronous Synchronize() is DESKTOP-ONLY. On Wasm (single-threaded Blazor, worker-pool
            // dispatch) the main thread cannot block-wait on in-flight worker kernels; the old behavior
            // only reaped already-completed tasks WITHOUT waiting, so a caller expecting completion read
            // stale/in-flight data. Throw so the misuse is loud instead of silently wrong — use
            // `await SynchronizeAsync()` (the real `await Task.WhenAll(_pendingWork)` drain).
            throw new NotSupportedException(
                "Synchronous Synchronize() is desktop-only (CPU/CUDA/OpenCL). On Wasm use " +
                "`await SynchronizeAsync()` — browser backends are async-only at the GPU boundary.");

        /// <summary>
        /// True: on Wasm a device-to-device copy is DEFERRED - ordered after the kernels that produce the
        /// source, but not finished when the sync <c>CopyFrom</c>/<c>CopyTo</c> returns (the single browser thread
        /// cannot block). Sync device copies are correct here; <c>await CopyFromAsync(...)</c> is only an eager
        /// completion. See <see cref="Accelerator.RequiresAsyncDeviceCopy"/>.
        /// </summary>
        public override bool RequiresAsyncDeviceCopy => true;

        /// <summary>
        /// The work queued so far that has not finished, or null if there is none: what a buffer disposed now
        /// must outlive (<see cref="WasmMemoryBuffer"/>'s deferred release). Every later operation awaits these,
        /// so waiting on this snapshot covers everything queued before the Dispose. Requests the pipeline ack,
        /// as <see cref="SynchronizeAsync"/> does, so pipelined dispatches report completion.
        /// </summary>
        internal Task[]? PendingWorkForDeferredRelease()
        {
            if (_pendingWork.Count == 0)
                return null;
            var pending = new List<Task>(_pendingWork.Count);
            foreach (var task in _pendingWork)
                if (!task.IsCompleted)
                    pending.Add(task);
            if (pending.Count == 0)
                return null;
            RequestPipelineAck();
            return pending.ToArray();
        }

        /// <summary>
        /// Asynchronously waits for all pending kernel dispatches to complete.
        /// Overrides the core no-op-on-Wasm <see cref="Accelerator.SynchronizeAsync"/>
        /// with the real worker-dispatch drain (the synchronous
        /// <see cref="Accelerator.Synchronize"/> only reaps already-completed tasks).
        /// </summary>
        public override async Task SynchronizeAsync()
        {
            if (_launchesSinceSync > 0)
            {
                _launchesPerSync = _launchesSinceSync;
                _launchesSinceSync = 0;
            }
            if (_pendingWork.Count > 0)
            {
                try
                {
                    RequestPipelineAck();
                    await Task.WhenAll(_pendingWork.ToArray());
                }
                finally
                {
                    // Drop what finished, and only that: a launch made while we waited is still pending
                    // (Clear() used to forget it, so the next SynchronizeAsync returned before it ran). A
                    // failure is reported by THIS call; it used to stay in the list and fail every later
                    // SynchronizeAsync too.
                    _pendingWork.RemoveAll(t => t.IsCompleted);
                }
            }
            // No write-back of every held range here (FlushResidencyIfIdle, until 5.4.92): whatever reads a buffer syncs that buffer first, ILGPU's
            // copies (SyncForHostRead) and the public SharedBuffer / TypedArrayView getters alike. It wrote back ranges nobody read: 13 GB across
            // SpawnDev.Codecs' Wasm jobs, which sync once a frame (Geordi, 5.4.93-local.1).
        }


        #endregion

        #region Helpers

        private static (int x, int y, int z) GetGridDimensions(object dimension)
        {
            return dimension switch
            {
                Index1D i1 => (i1.X, 1, 1),
                Index2D i2 => (i2.X, i2.Y, 1),
                Index3D i3 => (i3.X, i3.Y, i3.Z),
                LongIndex1D l1 => ((int)l1.X, 1, 1),
                LongIndex2D l2 => ((int)l2.X, (int)l2.Y, 1),
                LongIndex3D l3 => ((int)l3.X, (int)l3.Y, (int)l3.Z),
                KernelConfig config => (
                    config.GridDim.X * config.GroupDim.X,
                    config.GridDim.Y * config.GroupDim.Y,
                    config.GridDim.Z * config.GroupDim.Z),
                _ => throw new NotSupportedException($"Unsupported dimension type: {dimension.GetType()}")
            };
        }

        private (int x, int y, int z) GetGroupDimensions(KernelConfig config)
        {
            var groupDim = config.GroupDim;
            return (Math.Max(groupDim.X, 1), Math.Max(groupDim.Y, 1), Math.Max(groupDim.Z, 1));
        }

        /// <summary>
        /// Extracts the group size from the dimension object.
        /// For KernelConfig, returns GroupDim product.
        /// For auto-grouped kernels (Index1D/2D/3D), returns the estimated group size.
        /// </summary>
        private int GetGroupSize(object dimension, WasmCompiledKernel compiledKernel)
        {
            if (dimension is KernelConfig config)
            {
                return config.GroupDim.X * config.GroupDim.Y * config.GroupDim.Z;
            }
            // For auto-grouped kernels, the group size is determined by EstimateGroupSizeInternal
            // which returns 64 for the Wasm backend.
            return compiledKernel.HasBarriers ? 64 : 1;
        }

        #endregion

        #region Required Overrides (stubs)

        /// <summary>
        /// Returns a fixed group size of 64, ignoring the kernel, shared memory and
        /// <paramref name="maxGroupSize"/>.
        /// </summary>
        /// <param name="kernel">The kernel (unused).</param>
        /// <param name="dynamicSharedMemorySizeInBytes">Dynamic shared memory size (unused).</param>
        /// <param name="maxGroupSize">Maximum group size (unused).</param>
        /// <param name="groupSize">Receives 64.</param>
        /// <returns>64.</returns>
        protected override int EstimateGroupSizeInternal(
            Kernel kernel, int dynamicSharedMemorySizeInBytes,
            int maxGroupSize,
            out int groupSize)
        {
            groupSize = 64;
            return 64;
        }

        /// <summary>
        /// Returns a fixed group size of 64, ignoring the kernel, shared memory and
        /// <paramref name="maxGroupSize"/>.
        /// </summary>
        /// <param name="kernel">The kernel (unused).</param>
        /// <param name="computeSharedMemorySize">Shared memory size callback (unused).</param>
        /// <param name="maxGroupSize">Maximum group size (unused).</param>
        /// <param name="groupSize">Receives 64.</param>
        /// <returns>64.</returns>
        protected override int EstimateGroupSizeInternal(
            Kernel kernel, Func<int, int> computeSharedMemorySize,
            int maxGroupSize, out int groupSize)
        {
            groupSize = 64;
            return 64;
        }

        /// <summary>Returns 1; occupancy is not modeled on Wasm.</summary>
        /// <param name="kernel">The kernel (unused).</param>
        /// <param name="groupSize">The group size (unused).</param>
        /// <param name="dynamicSharedMemorySizeInBytes">Dynamic shared memory size (unused).</param>
        /// <returns>1.</returns>
        protected override int EstimateMaxActiveGroupsPerMultiprocessorInternal(
            Kernel kernel, int groupSize, int dynamicSharedMemorySizeInBytes) => 1;

        /// <summary>No-op; peer access is not supported on Wasm.</summary>
        /// <param name="otherAccelerator">The other accelerator.</param>
        protected override void EnablePeerAccessInternal(Accelerator otherAccelerator) { }
        /// <summary>No-op; peer access is not supported on Wasm.</summary>
        /// <param name="otherAccelerator">The other accelerator.</param>
        protected override void DisablePeerAccessInternal(Accelerator otherAccelerator) { }
        /// <summary>Returns false; peer access is not supported on Wasm.</summary>
        /// <param name="otherAccelerator">The other accelerator.</param>
        /// <returns>False.</returns>
        protected override bool CanAccessPeerInternal(Accelerator otherAccelerator) => false;

        /// <summary>Returns <c>default</c>; accelerator extensions are not supported on Wasm.</summary>
        /// <typeparam name="TExtension">The extension type.</typeparam>
        /// <typeparam name="TExtensionProvider">The extension provider type.</typeparam>
        /// <param name="provider">The extension provider (unused).</param>
        /// <returns><c>default</c> (null for reference types).</returns>
        public override TExtension CreateExtension<TExtension, TExtensionProvider>(TExtensionProvider provider) =>
            default!;

        /// <summary>Creates a new <see cref="WasmStream"/> for this accelerator.</summary>
        /// <returns>The new stream.</returns>
        protected override AcceleratorStream CreateStreamInternal() =>
            new WasmStream(this);

        /// <summary>Always throws; page locking is not supported on Wasm.</summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="ptr">The pinned host pointer.</param>
        /// <param name="numElements">The number of elements.</param>
        /// <returns>Never returns.</returns>
        /// <exception cref="NotSupportedException">Always.</exception>
        protected override PageLockScope<T> CreatePageLockFromPinnedInternal<T>(IntPtr ptr, long numElements) =>
            throw new NotSupportedException("Page locking is not supported in Wasm backend.");

        /// <summary>No-op; binding to the current thread needs no work on Wasm.</summary>
        protected override void OnBind() { }
        /// <summary>No-op; unbinding from the current thread needs no work on Wasm.</summary>
        protected override void OnUnbind() { }

        /// <summary>
        /// Disposes the accelerator: marks it disposed so new dispatches throw, faults any task still
        /// waiting on a worker reply, detaches its worker message handlers, and releases its private
        /// linear memory and private worker pool. The shared worker pool and the shared linear memory
        /// used by default accelerators stay alive; shared-pool workers still checked out by this
        /// accelerator are terminated and removed from the pool.
        /// </summary>
        /// <param name="disposing">True when called from <c>Dispose</c>.</param>
        protected override void DisposeAccelerator_SyncRoot(bool disposing)
        {
            if (disposing)
            {
                // Mark disposed before tearing down workers so any in-flight RunKernel call
                // rejects cleanly instead of queuing work onto a dead pool.
                _disposed = true;

                // Resident diagnostic: this accelerator is no longer live (see LiveAcceleratorCount).
                if (_liveAccelCounted) { _liveAccelCounted = false; s_liveAcceleratorCount--; }

                // Fault every TCS that's still waiting on a worker response. Worker.Terminate()
                // below kills the Promise chain without replying, so without this the awaiting
                // Task.WhenAll would hang forever — the "zombie dispatch" that holds worker state
                // alive in the test runner and cascades into the next test.
                TaskCompletionSource[] stranded;
                lock (_pendingTcsLock)
                {
                    stranded = _pendingTcs.ToArray();
                    _pendingTcs.Clear();
                }
                foreach (var tcs in stranded)
                    tcs.TrySetException(new ObjectDisposedException(nameof(WasmAccelerator),
                        "WasmAccelerator disposed while a kernel dispatch was in flight. The worker pool has been terminated."));

                _pendingWork.Clear();
                _initializedWorkersByKernel.Clear();
                _activeDispatchCount = 0;
                // An in-flight pipeline holds this memory group's gate: release it (another accelerator may be
                // waiting on it). Its worker stays in _acquiredWorkers, so it is terminated below like any
                // worker disposed mid-dispatch; its queued tasks were faulted with the other stranded TCSs.
                _pipelineInFlight = 0;
                EndPipeline(returnWorker: false);
                // Dispose only this accelerator's PRIVATE memory. A shared-memory accelerator
                // (UsesSharedMemory) keeps these instance fields null — its memory lives in the
                // process-static s_sharedWasmMemory, which OUTLIVES the accelerator by design (one
                // reservation per tab, like s_sharedWorkerPool) and is torn down only via
                // DisposeSharedWasmMemory(). So this is a no-op for shared accelerators and never
                // frees the shared memory out from under the next accelerator.
                _privateResidency?.FlushAll(drop: true);
                _cachedMemoryBuffer?.Dispose();
                _cachedMemoryBuffer = null;
                _cachedWasmMemory?.Dispose();
                _cachedWasmMemory = null;
                _cachedWasmPages = 0;

                // Detach THIS accelerator's per-worker handlers from the process-shared pool —
                // do NOT terminate idle workers (they outlive this accelerator and are reused by
                // the next one; see s_sharedWorkerPool). Without detaching, each disposed
                // accelerator's handler closures would stay attached to the persistent workers
                // (a managed leak that also keeps the disposed accelerator alive) and pile up as
                // dead no-op listeners on every worker, growing the per-response work each test.
                foreach (var kvp in _workerHandlers)
                {
                    var worker = kvp.Key;
                    var st = kvp.Value;
                    st.CurrentTcs = null;
                    st.Pipeline.Clear();
                    try
                    {
                        if (st.MsgHandler != null) worker.OnMessage -= st.MsgHandler;
                        if (st.ErrHandler != null) worker.OnError -= st.ErrHandler;
                    }
                    catch
                    {
                        // Detach is best-effort cleanup; a failure leaves a benign dead listener,
                        // never a wrong result. Swallow rather than risk surfacing teardown noise.
                    }
                }
                _workerHandlers.Clear();

                if (_useSharedPool)
                {
                    // Shared pool: reclaim any workers still CHECKED OUT (a dispatch was in flight
                    // at Dispose — abnormal/fire-and-forget dispose, not the drained common path).
                    // Such a worker may be running an orphaned kernel (e.g. a parked barrier fiber
                    // waiting on a gen counter that will never advance), so it must NOT be returned
                    // to the shared pool for the next accelerator to message — that would hand over
                    // a permanently-stuck worker. TERMINATE + REMOVE it from the pool instead; the
                    // pool regrows a fresh worker on the next shortfall. At a clean (drained)
                    // dispose this set is empty, so nothing is terminated and the shared pool stays
                    // bounded — the whole point of the persistent pool (no per-test create/terminate
                    // churn). The idle workers stay pooled for the next accelerator.
                    if (_acquiredWorkers.Count > 0)
                    {
                        foreach (var worker in _acquiredWorkers)
                        {
                            try { s_sharedWorkerPool?.Remove(worker); } catch { }
                            try { worker.Terminate(); worker.Dispose(); } catch { }
                        }
                    }
                }
                else
                {
                    // Private pool (explicit-WorkerCount accelerator): terminate its entire pool,
                    // the old per-accelerator lifecycle. Nothing is shared, so this can't affect
                    // any other accelerator.
                    _ownPool?.Dispose();
                    _ownPool = null;
                }
                _acquiredWorkers.Clear();
                _activePool = null;
            }
        }

        #endregion
    }

    /// <summary>
    /// Wasm-specific kernel wrapper.
    /// </summary>
    public class WasmKernel : Kernel
    {
        /// <summary>
        /// Creates a loaded Wasm kernel.
        /// </summary>
        /// <param name="accelerator">The owning accelerator.</param>
        /// <param name="compiledKernel">The compiled kernel (a <see cref="WasmCompiledKernel"/>).</param>
        /// <param name="launcher">The generated launcher method that calls <see cref="WasmAccelerator.RunKernel"/>.</param>
        public WasmKernel(Accelerator accelerator, CompiledKernel compiledKernel, MethodInfo launcher)
            : base(accelerator, compiledKernel, launcher) { }

        /// <summary>
        /// The compiled kernel, typed as <see cref="WasmCompiledKernel"/>.
        /// </summary>
        public new WasmCompiledKernel CompiledKernel => (WasmCompiledKernel)base.CompiledKernel;

        /// <inheritdoc/>
        public override void LaunchBoxed(AcceleratorStream stream, object dimension, object[] args) =>
            WasmAccelerator.RunKernel(this, stream, dimension, args);

        /// <summary>No-op; the kernel holds no native resources (the module bytes are managed).</summary>
        /// <param name="disposing">True when called from <c>Dispose</c>.</param>
        protected override void DisposeAcceleratorObject(bool disposing) { }
    }
}
