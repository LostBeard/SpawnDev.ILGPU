using System.Diagnostics.CodeAnalysis;
// ---------------------------------------------------------------------------------------
//                               SpawnDev.ILGPU.Wasm
//                    WebAssembly Compute Backend for Blazor WebAssembly
//
// File: WasmMemoryBuffer.cs
//
// Manages GPU memory buffers, each backed by its OWN SharedArrayBuffer (persistent device storage).
// Per dispatch the SAB is staged into/out of the shared WebAssembly linear memory on the MAIN thread
// (copy-IN before, copy-OUT after); workers run against the linear memory, NOT against per-buffer SABs
// (only the shared linear memory is PostMessage'd to workers). The SharedArrayBuffer backing enables
// zero-copy host-side reads/writes and SAB-to-SAB (Wasm-to-Wasm) device copies.
// ---------------------------------------------------------------------------------------

using global::ILGPU;
using global::ILGPU.Runtime;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.SpawnJS.Toolbox;

namespace SpawnDev.ILGPU.Wasm
{
    /// <summary>
    /// Wasm memory buffer backed by its own SharedArrayBuffer. Staged into/out of the shared
    /// WebAssembly linear memory per dispatch (workers run against the linear memory, not this SAB).
    /// </summary>
    public class WasmMemoryBuffer : MemoryBuffer, IBrowserMemoryBuffer
    {
        /// <summary>
        /// The SharedArrayBuffer backing this buffer.
        /// </summary>
        public SharedArrayBuffer SharedBuffer
        {
            // the buffer's bytes may still be held in the linear memory (WasmResidency, written back lazily): the caller sees them current
            get { SyncForHostRead(); return RawSharedBuffer; }
        }

        /// <summary>The SharedArrayBuffer as is, for ILGPU's own code that syncs (or writes back) itself. Reading it does not write back a
        /// range held in the linear memory (SynchronizeAsync no longer writes every held range back, 5.4.93).</summary>
        internal SharedArrayBuffer RawSharedBuffer { get; private set; }

        /// <summary>
        /// The linear memory that still holds this buffer's bytes from the last serialized dispatch, or null
        /// (<see cref="WasmResidency"/>). While set, <see cref="SharedBuffer"/> may be behind: every host read
        /// or write goes through <see cref="SyncForHostRead"/> / <see cref="SyncForHostWrite"/> first.
        /// </summary>
        internal WasmResidency? Residency;
        /// <summary>The residency that gave this buffer a home in its memory (WasmResidency.Commit), so a release frees it.</summary>
        internal WasmResidency? HomeOwner;
        /// <summary>Why the residency last let this buffer's range go (diagnostic: WasmAccelerator.ResidencyDiagnostic).</summary>
        internal string? ResidencyLostWhy;
        /// <summary>
        /// Serialized dispatches that only READ this buffer since it was last written (by a dispatch that may write it, or by the host): a home only for
        /// buffers read again and again without a write (WasmResidency.HomeFromUse). Counting every use homed SpawnDev.ILGPU.ML's pooled Kokoro
        /// intermediates too (a pool buffer is used by many tensors): Kokoro still ran 3.0 -> 4.0 / 6.6 s with homes on.
        /// </summary>
        internal int DispatchUses;
        /// <summary>Where the dispatch with layout <see cref="LayoutId"/> placed this buffer (WasmAccelerator.KeepLayout).</summary>
        internal long LayoutId, LayoutLength;
        internal int LayoutOffset;

        /// <summary>True once the buffer's JS objects are released (see <see cref="DisposeAcceleratorObject"/>).</summary>
        internal bool IsReleased { get; private set; }

        /// <summary>Brings <see cref="SharedBuffer"/> up to date before the host reads it (the held range stays, clean).</summary>
        internal void SyncForHostRead() => Residency?.Flush(this, drop: false);

        /// <summary>Brings <see cref="SharedBuffer"/> up to date and forgets the held range: the host is about to change it.</summary>
        internal void SyncForHostWrite(string why = "host write") => Residency?.Flush(this, drop: true, why);

        /// <summary>This buffer's id in the pipelined-dispatch helper (0 = never used by one). See
        /// WasmAccelerator.PostPipelined.</summary>
        internal int PipeId;

        /// <summary>
        /// The typed array view for this buffer (e.g., Int32Array, Float32Array).
        /// </summary>
        public TypedArray TypedArrayView
        {
            get { SyncForHostRead(); return RawTypedArrayView; }
        }

        /// <summary>A Uint8Array over <see cref="RawSharedBuffer"/>, for ILGPU's own code (see <see cref="RawSharedBuffer"/>).</summary>
        internal TypedArray RawTypedArrayView { get; private set; }

        /// <summary>
        /// Byte offset within the SharedArrayBuffer where this buffer starts.
        /// When the buffer owns its own SharedArrayBuffer, this is 0.
        /// </summary>
        public int ByteOffset { get; set; } = 0;

        /// <summary>
        /// Monotonic counter bumped on every host-side write to <see cref="SharedBuffer"/>
        /// (CopyFromHost / CopyFromJS / CopyFrom override). The dispatch's copy-OUT
        /// phase compares the buffer's current <see cref="HostWriteCounter"/> to the
        /// snapshot it took at copy-IN time; if they differ, the host has overwritten
        /// SharedBuffer during the in-flight dispatch and copy-OUT skips that buffer
        /// to preserve the host's write. Closes the 2026-05-03 Wasm copy-OUT race
        /// (per `_DevComms/SpawnDev.ILGPU/geordi-to-team-wasm-copy-out-race-2026-05-03.md`).
        /// </summary>
        public int HostWriteCounter { get; private set; }

        /// <summary>
        /// Snapshot-capture hook. MUST be called BEFORE any host-side mutation of
        /// <see cref="SharedBuffer"/> (i.e. before <c>TypedArrayView.Write</c> /
        /// <c>Set</c> / <c>WriteBytes</c>). If at least one in-flight dispatch
        /// has a pending intent on this buffer, this materializes the lazy
        /// snapshot from the CURRENT (pre-write) SharedBuffer contents so that
        /// dispatches whose queue-time <see cref="HostWriteCounter"/> matches the
        /// current value can still see their pre-write data when they run.
        ///
        /// For unchanged buffers (e.g. ML weights uploaded once with no follow-on
        /// host write) this is a no-op: <c>_pendingSnapshotIntents</c> may be
        /// non-zero but no second write triggers materialization. Multi-pass
        /// kernels with no host writes between dispatches similarly never
        /// materialize a snapshot — zero allocation overhead in the common case.
        /// (rc.16 RadixSort multi-pass regression fix + StyleMosaic ML reuse
        /// perf, 2026-05-05.)
        /// </summary>
        internal void PrepareHostWrite()
        {
            DispatchUses = 0; // a host write: the reads start over (WasmResidency.HomeFromUse)
            // every immediate host write path comes through here: the deferred copy-out lands first
            SyncForHostWrite();
            if (_pendingSnapshotIntents <= 0)
                return;

            // Snapshot the CURRENT SharedBuffer (pre-write contents) under a
            // tier keyed by the current HostWriteCounter. Every dispatch
            // currently pending whose queue-time HWC equals this value will
            // resolve to this snapshot at copy-IN time. If a tier already
            // exists at this HWC (multiple host writes happen back-to-back
            // with no intervening dispatch queue), keep the FIRST tier — its
            // snapshot still represents the pre-FIRST-write data the pending
            // intents wanted; the additional writes don't change what those
            // intents need.
            int hwcKey = HostWriteCounter;
            _snapshotsByHWC ??= new Dictionary<int, SharedArrayBuffer>();
            _snapshotRefCounts ??= new Dictionary<int, int>();
            if (_snapshotsByHWC.ContainsKey(hwcKey))
                return;
            var fresh = new SharedArrayBuffer((int)LengthInBytes);
            using var dst = new Uint8Array(fresh);
            using var src = new Uint8Array(RawSharedBuffer);
            dst.JSRef!.CallVoid("set", src);
            _snapshotsByHWC[hwcKey] = fresh;
            _snapshotRefCounts[hwcKey] = _pendingSnapshotIntents; // every pending intent shares this tier
            s_liveSnapshotBytes += LengthInBytes; // resident-SAB diagnostic (see LiveSnapshotBytes)
        }

        /// <summary>
        /// Bumps <see cref="HostWriteCounter"/>. MUST be called AFTER the host
        /// finishes writing <see cref="SharedBuffer"/>. Pair with
        /// <see cref="PrepareHostWrite"/> at the start of every host-write path.
        /// </summary>
        internal void NotifyHostWrite() => HostWriteCounter++;

        // ── Lazy queued-dispatch snapshot — host-write race defense + perf ──
        //
        // The original race that motivates this mechanism:
        //   1. CopyFromCPU writes data1 to SharedBuffer.
        //   2. RunKernel queues dispatch D1 (returns immediately, async task in flight).
        //   3. CopyFromCPU writes data2 to SharedBuffer.
        //   4. RunKernel queues dispatch D2.
        //   5. D1 resumes after awaiting prior tasks. Its copy-IN reads SharedBuffer
        //      = data2 (already overwritten by step 3). D1 runs with WRONG data.
        //
        // The previous implementation eagerly snapshotted SharedBuffer at every queue
        // time, which closed the race but allocated MB-sized SABs for every dispatch
        // even when no race ever fires. Multi-pass kernels (RadixSort) that sort
        // in-place hit a separate failure mode: the cached snapshot pinned pre-pass-1
        // data; pass-2 read it via the cache and silently re-sorted the original input
        // (TJ regression report 2026-05-05). And ML pipelines with reused weight
        // buffers paid 5GB+ of wasted allocations across 100+ dispatches.
        //
        // The lazy approach below fixes both:
        //   - Each dispatch registers a queue-time HostWriteCounter intent.
        //   - The snapshot is allocated ONLY on the first NotifyHostWrite that fires
        //     while at least one intent is pending — i.e. only when the race actually
        //     occurs. For multi-pass GPU kernels with no host writes, no allocation.
        //     For ML weight reuse, no allocation.
        //   - At dispatch start, copy-IN uses the snapshot iff HostWriteCounter has
        //     advanced past the dispatch's queue-time value (host wrote during our
        //     wait). Otherwise it reads SharedBuffer directly — which by then carries
        //     all prior dispatches' copy-OUT data, exactly what multi-pass needs.
        //   - The pinned snapshot is released when the LAST pending intent completes
        //     (no in-flight dispatch can still need it).

        /// <summary>
        /// Active dispatch-snapshot intent count. Incremented at RunKernel queue
        /// time, decremented when the dispatch's task completes (success or fault).
        /// Read by <see cref="PrepareHostWrite"/> to know whether to materialize a
        /// snapshot before mutating SharedBuffer.
        /// </summary>
        private int _pendingSnapshotIntents;

        /// <summary>
        /// Per-HWC pinned snapshots. Key = HostWriteCounter value AT WHICH the
        /// snapshot was captured (i.e. AT the moment of the host write that
        /// triggered the materialization, equivalent to the queue-time HWC of all
        /// dispatches that registered their intent before that host write).
        /// Each snapshot is reference-shared across every pending dispatch whose
        /// queue-time HWC equals the key. Released when the last referencing
        /// intent completes (tracked separately via <see cref="_snapshotRefCounts"/>).
        ///
        /// Null until the first host write fires while intents are pending (so the
        /// common case — ML weight reuse with no follow-on host writes, or
        /// multi-pass GPU kernels with no host writes between dispatches — never
        /// allocates this dictionary either).
        /// </summary>
        private Dictionary<int, SharedArrayBuffer>? _snapshotsByHWC;

        /// <summary>
        /// Reference counts per snapshot tier. Aligned with <see cref="_snapshotsByHWC"/>.
        /// When a tier's count drops to zero, both entries are removed and the
        /// SAB becomes eligible for JS GC.
        /// </summary>
        private Dictionary<int, int>? _snapshotRefCounts;

        /// <summary>
        /// Registers a dispatch-snapshot intent for this buffer. Returns the
        /// queue-time HostWriteCounter — pass it back to
        /// <see cref="GetSnapshotForDispatch"/> at copy-IN time. Always pair with
        /// a corresponding <see cref="CompleteDispatchIntent"/> in finally.
        ///
        /// If a snapshot already exists at the current HostWriteCounter (because
        /// a previous host-write tier captured it), this dispatch joins that
        /// tier — no new allocation. Otherwise, no snapshot is created here; the
        /// next host write (if any) materializes one for all currently-pending
        /// intents at the current HWC.
        /// </summary>
        internal int RegisterDispatchIntent()
        {
            _pendingSnapshotIntents++;
            int qhwc = HostWriteCounter;
            // Bump ref count if there's already a snapshot at our HWC tier (we
            // share it with any earlier intents queued in the same window).
            if (_snapshotRefCounts != null && _snapshotRefCounts.TryGetValue(qhwc, out var rc))
                _snapshotRefCounts[qhwc] = rc + 1;
            return qhwc;
        }

        /// <summary>
        /// Releases a dispatch-snapshot intent. When the last referencer of any
        /// snapshot tier completes, that tier's SAB is freed.
        /// </summary>
        internal void CompleteDispatchIntent(int queueTimeHostWriteCounter)
        {
            if (_pendingSnapshotIntents > 0) _pendingSnapshotIntents--;
            if (_snapshotRefCounts != null
                && _snapshotRefCounts.TryGetValue(queueTimeHostWriteCounter, out var rc))
            {
                rc--;
                if (rc <= 0)
                {
                    _snapshotRefCounts.Remove(queueTimeHostWriteCounter);
                    // BUGFIX 2026-06-14: actually free the snapshot SAB. The previous code Remove()'d
                    // the dict entry but never Disposed the SharedArrayBuffer (despite this method's
                    // doc claiming "that tier's SAB is freed"), so every full-buffer-size host-write
                    // snapshot leaked in the JS heap — the ~1.5 GiB ML-lane late-test leak (Tuvok trace
                    // 2026-06-14; invisible to LiveBufferBytes because it's a separate SAB path).
                    if (_snapshotsByHWC != null
                        && _snapshotsByHWC.TryGetValue(queueTimeHostWriteCounter, out var doneSnap))
                    {
                        _snapshotsByHWC.Remove(queueTimeHostWriteCounter);
                        doneSnap.Dispose();
                        s_liveSnapshotBytes -= LengthInBytes;
                    }
                }
                else
                {
                    _snapshotRefCounts[queueTimeHostWriteCounter] = rc;
                }
            }
            if (_pendingSnapshotIntents == 0)
            {
                // Dispose any snapshot SABs still resident (tiers not released by refcount) before
                // dropping the dicts — otherwise their JS SharedArrayBuffers leak (same root bug).
                DisposeAllSnapshots();
                _snapshotsByHWC = null;
                _snapshotRefCounts = null;
            }
        }

        /// <summary>Disposes every snapshot SAB still in <see cref="_snapshotsByHWC"/> and clears the
        /// resident-bytes accounting. Idempotent. Called on the last-intent-completes path and on Dispose.</summary>
        private void DisposeAllSnapshots()
        {
            if (_snapshotsByHWC == null) return;
            foreach (var kv in _snapshotsByHWC)
            {
                kv.Value.Dispose();
                s_liveSnapshotBytes -= LengthInBytes;
            }
            _snapshotsByHWC.Clear();
        }

        /// <summary>
        /// Returns the snapshot tier matching the dispatch's queue-time HWC, or
        /// null if no host write has clobbered SharedBuffer since the dispatch
        /// was queued — in which case caller reads SharedBuffer directly.
        /// </summary>
        internal SharedArrayBuffer? GetSnapshotForDispatch(int queueTimeHostWriteCounter)
        {
            // No host write has clobbered our queue-time data — SharedBuffer is
            // exactly what we want.
            if (HostWriteCounter == queueTimeHostWriteCounter)
                return null;

            // A host write happened. We need the snapshot from our queue-time
            // HWC tier — captured by PrepareHostWrite right before the host
            // overwrote SharedBuffer.
            if (_snapshotsByHWC != null
                && _snapshotsByHWC.TryGetValue(queueTimeHostWriteCounter, out var snap))
            {
                return snap;
            }
            return null;
        }

        /// <summary>
        /// Creates a new Wasm memory buffer.
        /// </summary>
        /// <param name="accelerator">The associated accelerator.</param>
        /// <param name="length">The number of elements to allocate.</param>
        /// <param name="elementSize">The size of each element in bytes.</param>
        /// <param name="bitsPerElement">
        /// Bits per element for packed sub-byte types (for example 4 for QInt4), or 0 for whole-byte
        /// types. Packed buffers allocate <c>ceil(length * bitsPerElement / 8)</c> bytes.
        /// </param>
        public WasmMemoryBuffer(
            Accelerator accelerator,
            long length,
            int elementSize,
            int bitsPerElement = 0)
            : base(accelerator, length, elementSize, bitsPerElement)
        {
            // Total bytes = LengthInBytes (packed ceil(N*bits/8) for sub-byte types like Int4;
            // = length*elementSize for whole-byte types).
            long totalBytesLong = LengthInBytes;
            if (totalBytesLong > int.MaxValue || totalBytesLong < 0)
                throw new ArgumentOutOfRangeException(nameof(length),
                    $"Buffer size {totalBytesLong} bytes exceeds maximum SharedArrayBuffer capacity (2GB)");
            int totalBytes = (int)totalBytesLong;
            RawSharedBuffer = new SharedArrayBuffer(totalBytes);

            // Create a Uint8Array view for raw data access
            RawTypedArrayView = new Uint8Array(RawSharedBuffer);

            // Resident-count diagnostic (2026-06-14): RESIDENT live-buffer count + bytes (inc here,
            // dec on dispose — NOT cumulative), to attribute the ML Wasm late-lane JS-heap leak
            // (Tuvok trace: heap 154→1644 MiB, ~2.9 MiB/test). If LiveBufferBytes does NOT return to
            // ~baseline after each test's accelerator.Dispose, undisposed SharedArrayBuffer-backed
            // buffers are the leak (accelerator.Dispose not freeing children, or callers not disposing).
            _liveBytes = totalBytes;
            _liveCounted = true;
            s_liveBufferCount++;
            s_liveBufferBytes += totalBytes;

            // NativePtr = 0: Wasm buffers don't use native pointers.
            // ArrayView.LoadEffectiveAddressAsPtr() returns NativePtr + Index * ElementSize.
            // With NativePtr=0, SubView offsets are purely Index-based (correct for Wasm).
            // The multi-pass scan (which needs non-zero NativePtr) is not used for Wasm —
            // Wasm routes to single-group scan via AcceleratorType.Wasm in ScanExtensions.
        }

        /// <summary>
        /// Copies data from the host to this buffer.
        /// Data crosses the .NET/JS boundary. For browser backends, prefer
        /// <see cref="CopyFromJS(TypedArray, long)"/> when data is already in JS.
        /// </summary>
        [UnconditionalSuppressMessage("Trimming", "IL2091", Justification = global::ILGPU.Util.TrimmingAnnotations.UnmanagedElement)]
        public void CopyFromHost<T>(T[] data) where T : unmanaged
        {
            if (TryDeferHostWrite(() =>
                {
                    var staged = new Uint8Array((long)data.Length * System.Runtime.CompilerServices.Unsafe.SizeOf<T>());
                    staged.Write(data);
                    return staged;
                }, 0))
                return;
            PrepareHostWrite();
            RawTypedArrayView.Write(data);
            NotifyHostWrite();
        }

        /// <summary>
        /// While dispatches are queued on the accelerator, a host write must not touch
        /// <see cref="SharedBuffer"/> yet: it has to land AFTER them (they may still read or write this
        /// buffer) and BEFORE any dispatch queued later. <paramref name="stage"/> copies the source bytes into
        /// a private array NOW - the caller may reuse or free its source as soon as this call returns - and
        /// the write is enqueued via <see cref="WasmAccelerator.EnqueueOrderedHostWrite"/>. Returns false (write
        /// immediately) when nothing is pending.
        /// </summary>
        private bool TryDeferHostWrite(Func<Uint8Array> stage, long targetByteOffset)
        {
            if (Accelerator is not WasmAccelerator wasmAccel || !wasmAccel.HasPendingWork)
                return false;
            wasmAccel.EnqueueOrderedHostWrite(this, stage(), targetByteOffset);
            return true;
        }

        /// <summary>
        /// Applies a staged host write in its turn in the work stream (see <see cref="TryDeferHostWrite"/>).
        /// </summary>
        /// <remarks>
        /// ⚠️ Deliberately NO <see cref="PrepareHostWrite"/>: every dispatch queued BEFORE this write has
        /// already completed, and the dispatches still holding intents were queued AFTER it - they must see
        /// the NEW bytes. A snapshot here would pin the pre-write data for them. The counter bump makes their
        /// copy-IN find no snapshot tier and read <see cref="SharedBuffer"/> directly.
        /// </remarks>
        internal void ApplyStagedHostWrite(Uint8Array staged, long targetByteOffset)
        {
            if (RawTypedArrayView == null)
                throw new ObjectDisposedException(nameof(WasmMemoryBuffer));
            SyncForHostWrite();
            RawTypedArrayView.Set(staged, targetByteOffset);
            NotifyHostWrite();
        }

        /// <inheritdoc/>
        public void CopyFromJS(TypedArray source, long targetByteOffset = 0)
        {
            if (RawTypedArrayView == null)
                throw new ObjectDisposedException(nameof(WasmMemoryBuffer));
            if (TryDeferHostWrite(() =>
                {
                    var staged = new Uint8Array(source.ByteLength);
                    using var src = new Uint8Array(source.Buffer, (int)source.ByteOffset, (int)source.ByteLength);
                    staged.Set(src);
                    return staged;
                }, targetByteOffset))
                return;
            PrepareHostWrite();
            // Use the typed Set(TypedArray, long) overload - zero .NET copy, JS-to-JS
            using var srcBytes = new Uint8Array(source.Buffer, (int)source.ByteOffset, (int)source.ByteLength);
            RawTypedArrayView.Set(srcBytes, targetByteOffset);
            NotifyHostWrite();
        }

        /// <inheritdoc/>
        public void CopyFromJS(ArrayBuffer source, long targetByteOffset = 0)
        {
            if (RawTypedArrayView == null)
                throw new ObjectDisposedException(nameof(WasmMemoryBuffer));
            if (TryDeferHostWrite(() =>
                {
                    var staged = new Uint8Array(source.ByteLength);
                    using var src = new Uint8Array(source);
                    staged.Set(src);
                    return staged;
                }, targetByteOffset))
                return;
            PrepareHostWrite();
            using var srcBytes = new Uint8Array(source);
            RawTypedArrayView.Set(srcBytes, targetByteOffset);
            NotifyHostWrite();
        }

        /// <summary>
        /// Copies data from this buffer to the host.
        /// </summary>
        [UnconditionalSuppressMessage("Trimming", "IL2091", Justification = global::ILGPU.Util.TrimmingAnnotations.UnmanagedElement)]
        public T[] CopyToHost<T>(long length) where T : unmanaged
        {
            GuardHostBufferRace(nameof(CopyToHost));
            SyncForHostRead();
            return RawTypedArrayView.Read<T>(0, length);
        }

        /// <summary>
        /// Copies data from this buffer to host asynchronously.
        /// Awaits all pending kernel dispatches before reading, matching
        /// desktop backends' implicit synchronization on readback.
        /// </summary>
        public async Task<T[]> CopyToHostAsync<T>(long length) where T : unmanaged
        {
            // Implicit sync before readback - match CUDA/OpenCL behavior where
            // CopyToCPU calls stream.Synchronize() before reading data
            if (Accelerator is WasmAccelerator wasmAccel)
                await wasmAccel.SynchronizeAsync();
            return CopyToHost<T>(length);
        }

        /// <summary>
        /// Real async GPU-&gt;CPU readback. Drains in-flight worker kernels first
        /// (the core synchronous <see cref="CopyTo"/> reads the SharedArrayBuffer
        /// immediately and would observe a partially-written buffer while workers are
        /// still running). Overrides <see cref="MemoryBuffer.CopyToRawAsync"/> so
        /// <c>ArrayView&lt;T&gt;.CopyToCPUAsync</c> and algorithm code are correct on Wasm.
        /// </summary>
        protected override async Task<byte[]> CopyToRawAsync(
            AcceleratorStream stream,
            long sourceOffsetInBytes,
            long lengthInBytes)
        {
            if (lengthInBytes < 0)
                throw new ArgumentOutOfRangeException(nameof(lengthInBytes));
            if (Accelerator is WasmAccelerator wasmAccel)
                await wasmAccel.SynchronizeAsync();
            if (lengthInBytes == 0)
                return System.Array.Empty<byte>();
            SyncForHostRead();
            using var u8 = new Uint8Array(
                RawSharedBuffer, (int)sourceOffsetInBytes, (int)lengthInBytes);
            return u8.ReadBytes();
        }

        /// <inheritdoc/>
        /// <remarks>
        /// Wasm <see cref="CopyFromJS(TypedArray, long)"/> is a JS-to-JS SharedArrayBuffer write
        /// (no 4-byte-alignment rule), so an <see cref="IJSReadStream"/> source uploads zero-copy -
        /// the bytes never enter the .NET/WASM managed heap. A plain .NET <see cref="System.IO.Stream"/>
        /// falls back to the managed base implementation.
        /// </remarks>
        protected override System.Threading.Tasks.Task CopyFromStreamRawAsync(
            AcceleratorStream stream,
            System.IO.Stream source,
            long targetOffsetInBytes,
            long lengthInBytes,
            int chunkSizeInBytes,
            System.Threading.CancellationToken cancellationToken)
        {
            if (source is IJSReadStream js)
                return BrowserStreamUpload.CopyFromJSReadStreamAsync(
                    this, js, targetOffsetInBytes, lengthInBytes, LengthInBytes,
                    chunkSizeInBytes, cancellationToken);
            return base.CopyFromStreamRawAsync(
                stream, source, targetOffsetInBytes, lengthInBytes,
                chunkSizeInBytes, cancellationToken);
        }

        /// <inheritdoc/>
        /// <remarks>
        /// Zero-copy save to an <see cref="IJSWriteStream"/> via chunked
        /// <see cref="CopyToHostUint8ArrayAsync"/> -&gt; <c>WriteUint8ArrayAsync</c> so the bytes never enter
        /// the .NET/WASM managed heap. A plain .NET <see cref="System.IO.Stream"/> target falls back to the
        /// managed base implementation (async readback -&gt; WriteAsync).
        /// </remarks>
        protected override System.Threading.Tasks.Task CopyToStreamRawAsync(
            AcceleratorStream stream,
            System.IO.Stream target,
            long sourceOffsetInBytes,
            long lengthInBytes,
            int chunkSizeInBytes,
            System.Threading.CancellationToken cancellationToken)
        {
            if (target is IJSWriteStream js)
                return BrowserStreamDownload.CopyToJSWriteStreamAsync(
                    this, js, sourceOffsetInBytes, lengthInBytes, LengthInBytes,
                    chunkSizeInBytes, cancellationToken);
            return base.CopyToStreamRawAsync(
                stream, target, sourceOffsetInBytes, lengthInBytes,
                chunkSizeInBytes, cancellationToken);
        }

        /// <summary>
        /// Waits for the accelerator's pending dispatches (<c>SynchronizeAsync</c>), then copies the range to a new
        /// <see cref="Uint8Array"/> (its own <c>ArrayBuffer</c>, not shared memory): later writes to the buffer do not
        /// change it. Returns an empty array when the buffer has no backing store.
        /// </summary>
        /// <remarks>
        /// Before 5.4.42 this returned a view of the buffer's <see cref="SharedArrayBuffer"/>, so a result a caller kept
        /// changed when the buffer was written again (SpawnDev.Codecs: an encoded file kept in JS changed with the next
        /// encode; Geordi, 2026-11-20). Library code that consumes the bytes at once uses the internal window instead.
        /// </remarks>
        /// <param name="sourceByteOffset">Byte offset of the first byte to copy. Default 0.</param>
        /// <param name="copyBytes">Number of bytes to copy; null means to the end of the buffer.</param>
        /// <returns>A new Uint8Array holding the requested range.</returns>
        /// <exception cref="ArgumentOutOfRangeException">The range lies outside the buffer.</exception>
        public async Task<Uint8Array> CopyToHostUint8ArrayAsync(long sourceByteOffset = 0, long? copyBytes = null)
        {
            using var window = await GetHostWindowAsync(sourceByteOffset, copyBytes);
            return window.Slice();
        }

        /// <summary>
        /// Waits for pending dispatches, then returns a <see cref="Uint8Array"/> VIEW over the range of this buffer's
        /// <see cref="SharedArrayBuffer"/> (no copy; later writes to the buffer show through it). For library code that
        /// reads the bytes at once and lets go of the view; never hand it to a caller.
        /// </summary>
        internal async Task<Uint8Array> GetHostWindowAsync(long sourceByteOffset = 0, long? copyBytes = null)
        {
            if (RawSharedBuffer == null) return new Uint8Array();
            // Implicit sync before readback - match desktop behavior
            if (Accelerator is WasmAccelerator wasmAccel)
                await wasmAccel.SynchronizeAsync();
            SyncForHostRead();
            long bufferSize = RawSharedBuffer.ByteLength;
            long actualCopyBytes = copyBytes ?? (bufferSize - sourceByteOffset);
            if (sourceByteOffset < 0 || sourceByteOffset > bufferSize)
                throw new ArgumentOutOfRangeException(nameof(sourceByteOffset),
                    $"Source offset {sourceByteOffset} is outside buffer bounds [0, {bufferSize})");
            if (actualCopyBytes < 0 || sourceByteOffset + actualCopyBytes > bufferSize)
                throw new ArgumentOutOfRangeException(nameof(copyBytes),
                    $"Copy range [{sourceByteOffset}, {sourceByteOffset + actualCopyBytes}) exceeds buffer size {bufferSize}");
            return copyBytes == null ?
                new Uint8Array(RawSharedBuffer, sourceByteOffset) :
                new Uint8Array(RawSharedBuffer, sourceByteOffset, copyBytes.Value);
        }

        /// <summary>
        /// Diagnostic flag (default false). When true, the synchronous host buffer ops
        /// (<see cref="MemSet"/> / <see cref="CopyTo"/> / <see cref="CopyToHost{T}"/>)
        /// throw if a dispatch touching this buffer is still in flight
        /// (<see cref="_pendingSnapshotIntents"/> &gt; 0) - i.e. the host is reading or
        /// zeroing a <see cref="SharedArrayBuffer"/> that worker kernels may still be
        /// writing. Enable in tests / diagnostics to ENUMERATE the sync-readback races
        /// that the async APIs (<c>CopyToHostAsync</c> / <c>CopyFromAsync</c> /
        /// <c>MemSetToZeroAsync</c> / <c>SynchronizeAsync</c>) are meant to replace; the
        /// intent counter is incremented synchronously at dispatch queue time and drops
        /// to zero only after a real drain, so a properly-awaited path never trips it.
        /// <c>CopyFrom*</c> are intentionally NOT guarded - they are protected by the
        /// lazy snapshot mechanism (<see cref="PrepareHostWrite"/>) by design.
        /// </summary>
        public static bool DetectHostBufferRaces;

        private void GuardHostBufferRace(string op)
        {
            if (DetectHostBufferRaces && _pendingSnapshotIntents > 0)
            {
                throw new InvalidOperationException(
                    $"WasmMemoryBuffer.{op} on a buffer with {_pendingSnapshotIntents} " +
                    "in-flight dispatch(es): the host is touching a SharedArrayBuffer that " +
                    "worker kernels may still be writing. Await accelerator.SynchronizeAsync() " +
                    "(or use CopyToHostAsync / CopyFromAsync / MemSetToZeroAsync) before this " +
                    "synchronous operation.");
            }
        }

        /// <inheritdoc/>
        /// <remarks>
        /// A fill is a host write: while dispatches are queued it is enqueued like <c>CopyFromCPU</c>
        /// (<see cref="TryDeferHostWrite"/>), after them and before every dispatch queued later. It used to fill
        /// <see cref="SharedBuffer"/> at once, under kernels still running: SpawnDev.Codecs' WebP decoder zeroes its
        /// state at the start of each decode while the previous decode's kernels are in flight, and from the second
        /// decode on it read garbage (2026-10-28). WebGPU and the desktop backends already order a memset after the
        /// kernels before it.
        /// </remarks>
        protected override void MemSet(
            AcceleratorStream stream,
            byte value,
            in ArrayView<byte> targetView)
        {
            int offset = (int)targetView.LoadEffectiveAddressAsPtr();
            int length = (int)targetView.LengthInBytes;
            if (TryDeferHostWrite(() =>
                {
                    var staged = new Uint8Array(length);
                    if (value != 0)
                        staged.JSRef!.CallVoid("fill", (int)value);
                    return staged;
                }, offset))
            {
                return;
            }
            GuardHostBufferRace(nameof(MemSet));
            PrepareHostWrite();
            using var view = new Uint8Array(RawSharedBuffer, offset, length);
            view.JSRef!.CallVoid("fill", (int)value);
            NotifyHostWrite();
        }

        /// <inheritdoc/>
        protected override void CopyTo(
            AcceleratorStream stream,
            in ArrayView<byte> sourceView,
            in ArrayView<byte> targetView)
        {
            int srcOffset = (int)sourceView.LoadEffectiveAddressAsPtr();
            int length = (int)sourceView.LengthInBytes;

            // Device to device: ILGPU calls CopyTo on the SOURCE buffer (view.CopyTo(target)), and the target can be
            // another Wasm buffer - which has no host pointer (Marshal.Copy threw ArgumentNullException "destination",
            // 2026-10-07, DeviceCopyToFromSourceSideTest). Take the same ORDERED path as target.CopyFrom(source), so the
            // copy still runs after any kernel producing this buffer.
            if (((IContiguousArrayView)targetView).Buffer is WasmMemoryBuffer wasmTarget)
            {
                // The target offset goes through (int) like srcOffset above. It was `(long)targetView.LoadEffectiveAddressAsPtr()`:
                // widening the 32-bit native int straight to long came out with GARBAGE HIGH BITS in the browser once the
                // path was hot (low word right: "Target copy range [30064771072, ...)" = 7 * 2^32, [412316860744, ...) =
                // 96 * 2^32 + 328; Geordi, SpawnDev.Codecs, 2026-11-19; only after many earlier copies in the page, the same
                // "wrong once hot" class as dotnet/runtime#136688), while the (int) source offset was always right. Every other
                // offset in this file is an int (buffers are 32-bit offsets in the linear memory).
                // Test: DeviceCopy_SubViewsAtOffsets_BothDirections.
                int dstOffset = (int)targetView.LoadEffectiveAddressAsPtr();
                wasmTarget.CopyFromBufferOrdered(stream, this, srcOffset, dstOffset, length);
                return;
            }

            GuardHostBufferRace(nameof(CopyTo));
            SyncForHostRead();
            using var srcUint8 = new Uint8Array(RawSharedBuffer, srcOffset, length);
            byte[] data = srcUint8.ReadBytes();

            unsafe
            {
                var targetPtr = targetView.LoadEffectiveAddressAsPtr();
                System.Runtime.InteropServices.Marshal.Copy(data, 0, targetPtr, length);
            }
        }

        /// <inheritdoc/>
        protected override void CopyFrom(
            AcceleratorStream stream,
            in ArrayView<byte> sourceView,
            in ArrayView<byte> targetView)
        {
            int length = (int)sourceView.LengthInBytes;

            // Fail-loud guard (shared across browser backends; default OFF): bulk data must stream
            // JS-side, never through the .NET heap. See BrowserBufferPolicy.
            BrowserBufferPolicy.CheckHostCopy(length, "Wasm");

            int dstOffset = (int)targetView.LoadEffectiveAddressAsPtr();
            var srcPtrForStage = sourceView.LoadEffectiveAddressAsPtr();
            if (TryDeferHostWrite(() =>
                {
                    // Copy the CPU source out of the WASM heap NOW, inside this synchronous call - the
                    // caller's array may change or be freed once CopyFromCPU returns.
                    var staged = new Uint8Array(length);
                    using var heapView = new HeapView<byte, Uint8Array>(srcPtrForStage, length);
                    staged.Set(heapView.View);
                    return staged;
                }, dstOffset))
                return;

            // Write to SharedArrayBuffer
            PrepareHostWrite();
            using var dstUint8 = new Uint8Array(RawSharedBuffer, dstOffset, length);

            // ZERO-COPY host->device: the CPU source already lives in WASM linear memory (its native
            // address is a byte offset into Module.HEAPU8.buffer), so view it as a Uint8Array and JS->JS
            // .Set it straight into the destination SharedArrayBuffer view - no intermediate .NET byte[],
            // no Marshal.Copy, no WriteBytes marshal. The bytes never enter the managed heap in transit.
            unsafe
            {
                var srcPtr = sourceView.LoadEffectiveAddressAsPtr();
                // HeapViewPtr wraps the CPU source's WASM-heap bytes; srcView is built against the live heap
                // and consumed within this synchronous window. As of BlazorJS 3.5.22+ a heap view detached by
                // a memory.grow is transparently re-attached on revive (HeapView.UsePrimer now defaults false -
                // no forced-GC priming). Verified detach-safe by the full ILGPU 6-backend PMT on BlazorJS 3.5.25
                // (the old "external Instance reference no longer exists" class no longer fires).
                using var heapView = new HeapView<byte, Uint8Array>(srcPtr, length);
                dstUint8.Set(heapView.View);
            }
            NotifyHostWrite();
        }

        /// <summary>
        /// ORDER-PRESERVING device-to-device copy entry (overrides <see cref="MemoryBuffer.CopyFromBufferOrdered"/>).
        /// A genuine Wasm-to-Wasm device copy is ENQUEUED into the accelerator's serialized work stream
        /// so it runs AFTER any producing kernel - the worker pool is not a single ordered queue, so an
        /// IMMEDIATE SharedArrayBuffer copy would read stale data (the device-copy ordering race). The
        /// call returns immediately (non-blocking, like WebGPU's queued CopyBufferToBuffer); the bytes
        /// are guaranteed after the next dependent dispatch (RunKernelAsync awaits _pendingWork) or
        /// <see cref="WasmAccelerator.SynchronizeAsync"/>. Bounds are validated SYNCHRONOUSLY here so bad
        /// args throw at the call site, not inside the deferred task. A host&lt;-&gt;device copy
        /// (non-Wasm source = a CPU staging buffer) is not a kernel-ordering race, so it copies
        /// immediately via <see cref="CopyFromBufferCore"/>.
        /// </summary>
        protected override void CopyFromBufferOrdered(
            AcceleratorStream stream,
            MemoryBuffer sourceBuffer,
            long sourceOffsetInBytes,
            long targetOffsetInBytes,
            long lengthInBytes)
        {
            if (sourceBuffer is WasmMemoryBuffer wasmSource && Accelerator is WasmAccelerator wasmAccel)
            {
                ValidateBufferCopyBounds(wasmSource, sourceOffsetInBytes, targetOffsetInBytes, lengthInBytes);
                wasmAccel.EnqueueOrderedDeviceCopy(
                    this, wasmSource, sourceOffsetInBytes, targetOffsetInBytes, lengthInBytes);
                return;
            }
            // Host<->device (non-Wasm source): no kernel-ordering race - copy immediately.
            CopyFromBufferCore(
                stream, sourceBuffer, sourceOffsetInBytes, targetOffsetInBytes, lengthInBytes);
        }

        /// <summary>
        /// IMMEDIATE device-to-device copy primitive (Wasm-to-Wasm via SharedArrayBuffer TypedArray,
        /// bypassing Marshal.Copy which needs native pointers). Reached ONLY when the producer is
        /// already known complete: the post-drain path (<see cref="MemoryBuffer.CopyFromBufferAfterDrain"/>,
        /// used by <c>CopyFromAsync</c> / <c>CopyFromUnchecked</c>) and the deferred ordered task in
        /// <see cref="WasmAccelerator.EnqueueOrderedDeviceCopy"/>. Sync <c>CopyFrom</c> does NOT reach
        /// here directly - it routes through <see cref="CopyFromBufferOrdered"/> which enqueues instead.
        /// </summary>
        protected override void CopyFromBufferCore(
            AcceleratorStream stream,
            MemoryBuffer sourceBuffer,
            long sourceOffsetInBytes,
            long targetOffsetInBytes,
            long lengthInBytes)
        {
            if (sourceBuffer is WasmMemoryBuffer wasmSource)
            {
                ValidateBufferCopyBounds(wasmSource, sourceOffsetInBytes, targetOffsetInBytes, lengthInBytes);
                wasmSource.SyncForHostRead();
                // the target's range held in the linear memory (e.g. a KV cache at its home) takes the same bytes and stays
                var held = Residency;
                bool keepHeld = held != null && held.PrepareCopyInto(this, targetOffsetInBytes, lengthInBytes);
                if (!keepHeld) SyncForHostWrite("device copy");

                // Wasm-to-Wasm: copy between SharedArrayBuffers via JS TypedArray
                using var srcView = new Uint8Array(
                    wasmSource.RawSharedBuffer,
                    (int)sourceOffsetInBytes,
                    (int)lengthInBytes);
                using var dstView = new Uint8Array(
                    RawSharedBuffer,
                    (int)targetOffsetInBytes,
                    (int)lengthInBytes);
                dstView.JSRef!.CallVoid("set", srcView);
                if (keepHeld) held!.CopyIntoHeld(this, targetOffsetInBytes, dstView);
                return;
            }
            // Non-Wasm source: fall back to default (via native pointer)
            base.CopyFromBufferCore(
                stream, sourceBuffer,
                sourceOffsetInBytes, targetOffsetInBytes, lengthInBytes);
        }

        /// <summary>Immediate device-to-device copy invoked by the deferred ordered task in
        /// <see cref="WasmAccelerator.EnqueueOrderedDeviceCopy"/> once the producer has drained.
        /// Internal so the accelerator can reach the protected <see cref="CopyFromBufferCore"/>.</summary>
        internal void CopyFromBufferCoreImmediate(
            MemoryBuffer source, long sourceOffsetInBytes, long targetOffsetInBytes, long lengthInBytes)
            => CopyFromBufferCore(
                Accelerator.DefaultStream, source, sourceOffsetInBytes, targetOffsetInBytes, lengthInBytes);

        /// <summary>Validates a Wasm-to-Wasm copy range against both SharedArrayBuffer sizes. Run
        /// synchronously at the sync call site so out-of-range args throw there, not in a deferred task.</summary>
        private void ValidateBufferCopyBounds(
            WasmMemoryBuffer wasmSource, long sourceOffsetInBytes, long targetOffsetInBytes, long lengthInBytes)
        {
            if (sourceOffsetInBytes + lengthInBytes > wasmSource.RawSharedBuffer.ByteLength)
                throw new ArgumentOutOfRangeException(nameof(sourceOffsetInBytes),
                    $"Source copy range [{sourceOffsetInBytes}, {sourceOffsetInBytes + lengthInBytes}) exceeds source buffer size {wasmSource.RawSharedBuffer.ByteLength}");
            if (targetOffsetInBytes + lengthInBytes > RawSharedBuffer.ByteLength)
                throw new ArgumentOutOfRangeException(nameof(targetOffsetInBytes),
                    $"Target copy range [{targetOffsetInBytes}, {targetOffsetInBytes + lengthInBytes}) exceeds target buffer size {RawSharedBuffer.ByteLength}");
        }

        // ── Resident-count diagnostics (2026-06-14) ──
        // Live (currently-undisposed) WasmMemoryBuffer count + total resident bytes. RESIDENT, not
        // cumulative — they go back down on dispose, so a climbing curve across a test lane means a
        // genuine leak (see the ctor note). Lesson from the prior mis-diagnosis: a monotonic counter
        // (TotalKernelsCompiled) is NOT a memory proxy; these are the real resident measure.
        private static int s_liveBufferCount;
        private static long s_liveBufferBytes;
        private static long s_liveSnapshotBytes;
        private readonly int _liveBytes;
        private bool _liveCounted;
        /// <summary>Number of WasmMemoryBuffers currently alive (constructed, not yet disposed).</summary>
        public static int LiveBufferCount => s_liveBufferCount;
        /// <summary>Total resident bytes across all live WasmMemoryBuffers' primary SharedArrayBuffers.</summary>
        public static long LiveBufferBytes => s_liveBufferBytes;
        /// <summary>Total resident bytes of host-write SNAPSHOT SharedArrayBuffers (the SEPARATE SAB path —
        /// full-buffer-size copies materialized by <see cref="PrepareHostWrite"/>). This was the invisible
        /// ML-lane leak: snapshots were removed from the dict but never Disposed. If this climbs across a
        /// lane, snapshot SABs are leaking; it should now return to ~0 between tests.</summary>
        public static long LiveSnapshotBytes => s_liveSnapshotBytes;

        /// <inheritdoc/>
        protected override void DisposeAcceleratorObject(bool disposing)
        {
            if (disposing)
            {
                // Work queued before this Dispose may still read or write this buffer (a kernel's copy-IN /
                // copy-OUT, a staged host write, a deferred device copy, a pipelined op): disposing a buffer
                // with work pending is legal ILGPU (CUDA's free and WebGPU's destroy both wait for it). So
                // the JS objects are released only after that work has finished. Releasing them at once made
                // a queued copy build a view over a released SharedArrayBuffer reference - a zero-length
                // array - and fail with "RangeError: offset is out of bounds" (SpawnDev.Codecs'
                // Mp3EncoderGpu: a `using var` scratch buffer ended its scope before the final sync,
                // 2026-11-16; test DisposeWithPendingWork_QueuedWorkCompletes).
                var pending = (Accelerator as WasmAccelerator)?.PendingWorkForDeferredRelease();
                if (pending == null)
                    ReleaseJsResources();
                else
                    _ = ReleaseJsResourcesAfterAsync(pending);
            }
            // Decrement the resident counters exactly once (dispose may run on the finalizer path too).
            if (_liveCounted)
            {
                _liveCounted = false;
                s_liveBufferCount--;
                s_liveBufferBytes -= _liveBytes;
            }
        }

        /// <summary>
        /// Releases the buffer's JS objects: its pipeline registration, views, SharedArrayBuffer and any
        /// host-write snapshot SABs still resident (otherwise their full-buffer-size JS SharedArrayBuffers leak).
        /// </summary>
        private void ReleaseJsResources()
        {
            Residency?.Forget(this);
            HomeOwner?.Forget(this);
            IsReleased = true;
            if (PipeId != 0) { WasmAccelerator.UnregisterPipeBuffer(PipeId); PipeId = 0; }
            RawTypedArrayView?.Dispose();
            RawSharedBuffer?.Dispose();
            DisposeAllSnapshots();
            _snapshotsByHWC = null;
            _snapshotRefCounts = null;
        }

        /// <summary>
        /// Releases the JS objects once the work queued before Dispose has finished, whether it succeeded or
        /// not (a failure is reported by the caller's own SynchronizeAsync, not here).
        /// </summary>
        private async Task ReleaseJsResourcesAfterAsync(Task[] pending)
        {
            try
            {
                await Task.WhenAll(pending);
            }
            catch
            {
                // reported by SynchronizeAsync
            }
            finally
            {
                ReleaseJsResources();
            }
        }
    }
}
