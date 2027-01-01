using ILGPU;
using ILGPU.Runtime;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.ILGPU.WebGPU;

/// <summary>
/// A captured, replayable WebGPU dispatch plan - the browser twin of a CUDA graph.
///
/// During a capture pass (<see cref="WebGPUAccelerator.BeginDispatchCapture"/> ..
/// <see cref="WebGPUAccelerator.EndDispatchCapture"/>) every kernel dispatch the accelerator encodes
/// is ALSO recorded here as a flat JS-array entry <c>[pipeline, bindGroup, x, y, z]</c>. The JS
/// array holding the <c>GPUComputePipeline</c>/<c>GPUBindGroup</c> objects is what keeps them alive
/// for replay - the dispatch path's own .NET wrapper disposal is unaffected. The plan additionally
/// takes ownership of the per-dispatch scalar-params buffers (they would otherwise return to the
/// scalar pool and be OVERWRITTEN by later dispatches) and coalesced param buffers (they would
/// otherwise be destroyed at flush).
///
/// <see cref="ReplayAsync"/> re-encodes the whole plan with a SINGLE .NET-&gt;JS interop crossing:
/// a JS loop (see wwwroot/webgpuDispatchPlan.js) puts each run of dispatches into one compute pass (every dispatch
/// is a usage scope of its own, so their order holds), and submits them in batches of
/// <c>WebGPUBackend.MaxReplayPassesPerSubmit</c> passes. It submitted ONE command buffer for the whole
/// plan until 2026-09-15, when that was measured to LOSE THE DEVICE on a large graph - see that
/// property's remarks.
/// This removes the per-dispatch interop cost (the dominant term of a graph-executor forward on
/// WebGPU) exactly like <c>cuGraphLaunch</c> removes per-kernel launch prep on CUDA.
///
/// VALIDITY CONTRACT (same as CUDA graph capture): a replay re-runs the captured dispatches against
/// the SAME buffers with the SAME parameters. It is only correct when every buffer the plan's bind
/// groups reference is still alive and still plays the same role - i.e. capture under a stable-buffer
/// regime (pre-warmed pool, stable param slots, no mid-forward recycling) at a FIXED input shape,
/// write fresh input data into the captured input buffer(s) before each replay, and do not interleave
/// non-replay work that recycles those buffers. Bind-group caching must be OFF during capture
/// (a cache-hit rewrites its owned scalar buffer, which would retroactively corrupt earlier plan
/// entries); <see cref="WebGPUAccelerator.BeginDispatchCapture"/> enforces this.
/// </summary>
public sealed class WebGPUDispatchPlan : IDisposable
{
    private static Task? _helperLoad;
    private readonly WebGPUAccelerator _accelerator;
    private readonly SpawnDev.SpawnJS.JSObjects.Array _plan;
    private readonly List<GPUBuffer> _retainedScalarBuffers = new();
    private readonly List<GPUBuffer> _retainedCoalesceBuffers = new();
    private readonly Dictionary<int, int> _groupsRecorded = new();      // entry of a launch in one dimension -> its groups
    private bool _disposed;

    /// <summary>Number of dispatches recorded into this plan.</summary>
    public int DispatchCount { get; private set; }

    /// <summary>
    /// When set BEFORE capture, every recorded compute dispatch also snapshots its packed
    /// _scalar_params upload (the retained buffer + the exact bytes written) into
    /// <see cref="ScalarSnapshots"/>, and every recorded copy logs (entryIndex, dstOffset) into
    /// <see cref="CopyEntries"/>. This is the PATCH SURFACE for parameterized replay: a driver that
    /// captures two plans at two values of a loop variable (e.g. an LLM decode step at pastLen P and
    /// P+1) can diff the snapshots to find every scalar byte and copy offset that depends on the
    /// variable, then patch them per replay (<see cref="PatchScalarInt"/> /
    /// <see cref="PatchCopyDstOffsetsAsync"/>).
    /// </summary>
    public bool CaptureScalarSnapshots { get; set; }

    /// <summary>What the host wrote for the arguments of each dispatch: the dispatch's plan entry index, the retained
    /// buffer its bind group references, and the exact bytes. The scalars of a dispatch share one buffer. An argument that
    /// is a struct with a buffer of its own, and the dimensions of a view with more than one, have one each, so an entry
    /// index can come several times, in the order of the arguments with the shared one last. A dispatch without any of
    /// them is absent. A struct is as it is in .NET's memory, with its padding. Populated only when
    /// <see cref="CaptureScalarSnapshots"/>.</summary>
    public List<(int EntryIndex, GPUBuffer Buffer, byte[] Bytes)> ScalarSnapshots { get; } = new();

    /// <summary>Recorded copyBufferToBuffer entries (entry index + src/dst byte offsets + size).
    /// Populated only when <see cref="CaptureScalarSnapshots"/>.</summary>
    public List<(int EntryIndex, ulong SrcOffset, ulong DstOffset, ulong Size)> CopyEntries { get; } = new();

    private readonly List<(GPUBuffer Buffer, byte[] Bytes)> _pendingScalars = new();

    /// <summary>Called by the dispatch path right after each writeBuffer for an argument (the packed scalars, a struct,
    /// the dimensions of a view); attached to the NEXT recorded dispatch (upload always precedes Record in the dispatch
    /// flow). A struct was not noted until 5.4.103: a value of the loop in one stayed as it was recorded, in silence.</summary>
    internal void NoteScalarUpload(GPUBuffer buffer, byte[] bytes)
    {
        // 🔴 COUNT IT FIRST, AND UNCONDITIONALLY. The packed scalar-params upload is a
        // `queue.writeBuffer` - a HOST WRITE - issued once per dispatch, and it is exactly the kind of
        // work a replayed plan cannot reproduce (see HostWriteCount). It used to be counted nowhere: this
        // method returned immediately unless the caller had opted into snapshots, and the NoteHostWrite
        // census only hooked WebGPUBuffer's own upload paths.
        //
        // ⚠️ SO "host writes inside the capture window: 0" WAS NEVER PROOF - it was a census that did not
        // look at the busiest CPU->GPU path in the engine. That number was reported on 2026-09-03 as
        // evidence the plan was complete, while ZipVoice's captured decoder disagreed with the forward it
        // had just recorded in 16,900 of 16,900 values. An instrument that cannot see the suspect returns
        // zero and reads like an alibi.
        //
        // The counter is deliberately independent of CaptureScalarSnapshots: the snapshot list is an
        // opt-in debugging surface, whereas whether the window contains unreplayable host writes is a
        // property of the capture itself and must be true every time.
        //
        // ⚠️ COUNTED IS NOT CONDEMNED. These particular writes are benign - RetainScalarBuffers moves each
        // dispatch's scalar buffer into the plan, so it is never recycled and the recorded bind group
        // keeps its own parameters. The point of counting them is that HostWriteCount minus
        // ScalarParamWriteCount is the number that was always meant to be zero, and nobody could compute
        // it while this path was invisible.
        NoteHostWrite(bytes.Length);
        ScalarParamWriteCount++;

        if (!CaptureScalarSnapshots) return;
        _pendingScalars.Add((buffer, (byte[])bytes.Clone()));
    }

    /// <summary>
    /// CPU-&gt;GPU <c>queue.writeBuffer</c> calls that happened while this plan was recording.
    /// </summary>
    /// <remarks>
    /// 🔴 A HOST WRITE IS NOT REPLAYABLE, and it is invisible in the plan. A plan records dispatches,
    /// copyBufferToBuffer and clearBuffer - all three are command-encoder work. <c>queue.writeBuffer</c> is
    /// not: it moves bytes the CPU is holding. On replay it simply does not happen, so the destination keeps
    /// whatever the capture pass last left there. If those bytes were constant that is harmless; if they
    /// depended on this call's inputs, the replay is confidently wrong and nothing about the output looks
    /// broken.
    /// <para>
    /// MEASURED 2026-09-03 on ZipVoice's fm_decoder: a replay of the captured plan did not reproduce the
    /// forward it recorded AT THE EXACT INPUTS IT CAPTURED - 16,900 of 16,900 values differ, worst 0.711702
    /// (<c>Pipeline_ZipVoice_CaptureReplayFidelity</c>). "At the captured inputs" rules out every
    /// input-plumbing explanation and says the plan is missing WORK. Counting host writes inside the window
    /// is how that stops being a deduction and becomes a number.
    /// </para>
    /// <para>
    /// ⚠️ SUBTRACT <see cref="ScalarParamWriteCount"/> BEFORE DRAWING A CONCLUSION. Measured 2026-09-04,
    /// that same capture contains 8,141 host writes and ALL 8,141 are the benign per-dispatch scalar-params
    /// upload, whose buffers the plan retains. The unreplayable-work total for ZipVoice is therefore ZERO,
    /// and the replay divergence is NOT explained by this counter. It is also not a replay problem at all:
    /// the same test reports <c>observe pass: 0 differ | CAPTURE pass: 16,900 differ</c>, and both of those
    /// are ordinary forwards - the pass being recorded already computed the wrong answer.
    /// </para>
    /// </remarks>
    public int HostWriteCount { get; private set; }

    /// <summary>Total bytes of the host writes counted by <see cref="HostWriteCount"/>.</summary>
    public long HostWriteBytes { get; private set; }

    /// <summary>
    /// The subset of <see cref="HostWriteCount"/> that is the upload of a dispatch's arguments: its packed scalars, its
    /// structs and the dimensions of its views.
    /// </summary>
    /// <remarks>
    /// Split out because the two kinds of host write have completely different meanings. A TENSOR upload
    /// inside the window is unreplayable work: the plan does not carry it, so a replay leaves the
    /// destination holding whatever the capture pass left there. A SCALAR-PARAMS write is normally
    /// BENIGN, and it is worth being precise about why, because the count is alarming and the conclusion
    /// is not:
    /// <para>
    /// ⚠️ While a plan is recording, <c>RetainScalarBuffers</c> MOVES each dispatch's scalar buffer into
    /// the plan and CLEARS the caller's list, so it is never handed back to the pool and no later
    /// dispatch can overwrite it. Each recorded bind group therefore keeps its own parameters and a
    /// replay needs no re-upload. I initially wrote the opposite here - that the bind groups reference
    /// recycled pooled buffers - and it is wrong; the retention is deliberate and correct
    /// (see the ownership comment at the <c>capturePlan.Record</c> call site).
    /// </para>
    /// <para>
    /// So what is this number FOR? Two things. (1) The census that was supposed to find unreplayable work
    /// could not see the busiest CPU-&gt;GPU path in the engine, so its "0 host writes" was not evidence of
    /// anything and was cited as though it were. (2) It bounds the cost: 8,141 writes of 117.1 KiB per
    /// ZipVoice decoder capture, one per dispatch. A non-zero count here is expected; a non-zero
    /// <see cref="HostWriteCount"/> MINUS this value is the alarming case.
    /// </para>
    /// </remarks>
    public int ScalarParamWriteCount { get; private set; }

    /// <summary>
    /// The plan recording for the CURRENT async flow, if any - reachable from the buffer layer.
    /// </summary>
    /// <remarks>
    /// ⚠️ Static because the CPU-&gt;GPU upload path lives on <c>WebGPUNativeAccelerator</c>, which has no
    /// reference to the <c>WebGPUAccelerator</c> that owns the capture. ⚠️ AsyncLocal, NOT a plain static:
    /// a plain static made every concurrent flow (a video loop's frame copy, an audio loop's kernels) part of
    /// the recording (Riker, AssistZ 2026-11-06). Blazor WASM is single-threaded but the ExecutionContext
    /// still flows per await chain, so a loop started before the capture does not see it. A sealed plan
    /// reads as null, so a value left behind in a flow that did not end the capture is inert.
    /// </remarks>
    internal static WebGPUDispatchPlan? Recording => _recordingForFlow.Value is { IsSealed: false } plan ? plan : null;

    private static readonly System.Threading.AsyncLocal<WebGPUDispatchPlan?> _recordingForFlow = new();

    /// <summary>Sets (or clears) the recording plan for the calling async flow. Begin/EndDispatchCapture only.</summary>
    internal static void SetRecordingForCurrentFlow(WebGPUDispatchPlan? plan) => _recordingForFlow.Value = plan;

    /// <summary>Called from the CPU-&gt;GPU upload paths while a plan is recording. See <see cref="HostWriteCount"/>.</summary>
    internal void NoteHostWrite(long bytes)
    {
        HostWriteCount++;
        HostWriteBytes += bytes;
    }

    /// <summary>True once <see cref="WebGPUAccelerator.EndDispatchCapture"/> sealed this plan.</summary>
    public bool IsSealed { get; internal set; }

    internal WebGPUDispatchPlan(WebGPUAccelerator accelerator)
    {
        _accelerator = accelerator;
        _plan = new SpawnDev.SpawnJS.JSObjects.Array();
    }

    // Plan records are flat 7-element tagged groups (see wwwroot/webgpuDispatchPlan.js):
    //   [0, pipeline, bindGroup, x, y, z, 0]                     dispatch
    //   [1, srcBuffer, srcOfs, dstBuffer, dstOfs, size, 0]       copyBufferToBuffer
    //   [2, buffer, ofs, size, 0, 0, 0]                          clearBuffer
    // Offsets/sizes travel as double (JS number) - always < 2^53 in practice.

    /// <summary>Record one dispatch (called from the accelerator's dispatch path during capture).</summary>
    internal void Record(GPUComputePipeline pipeline, GPUBindGroup bindGroup, uint x, uint y, uint z)
    {
        _plan.JSRef!.CallVoid("push", 0, pipeline, bindGroup, (int)x, (int)y, (int)z, 0);
        if (y == 1 && z == 1) _groupsRecorded[DispatchCount] = (int)x;
        foreach (var (buffer, bytes) in _pendingScalars) ScalarSnapshots.Add((DispatchCount, buffer, bytes));
        _pendingScalars.Clear();
        DispatchCount++;
    }

    /// <summary>
    /// Marks the dispatch just recorded so the replay submits right after it (its record's 7th slot = 1). WORKAROUND
    /// support for https://github.com/LostBeard/SpawnDev.ILGPU/issues/10: the live dispatch path submits after a kernel
    /// with large function-scope arrays on NVIDIA, and a replay of the captured plan must keep that boundary.
    /// </summary>
    internal void MarkSubmitAfterLastDispatch()
    {
        if (DispatchCount == 0) return;
        // Every record is 7 slots (Record / RecordCopy / RecordClear each push 7 and count 1), and this is called
        // right after Record, so the last record is the dispatch to mark.
        _plan.JSRef!.Set(DispatchCount * 7 - 1, 1);
        SubmitBoundaryCount++;
    }

    /// <summary>Number of recorded dispatches the replay submits after (see <see cref="MarkSubmitAfterLastDispatch"/>).</summary>
    public int SubmitBoundaryCount { get; private set; }

    /// <summary>Record an encoder-level buffer copy (Concat assembly, coalesce gathers, device copies) -
    /// these move data recomputed by earlier replayed dispatches, so a replay must re-run them in order.</summary>
    internal void RecordCopy(GPUBuffer src, ulong srcOffset, GPUBuffer dst, ulong dstOffset, ulong size)
    {
        _plan.JSRef!.CallVoid("push", 1, src, (double)srcOffset, dst, (double)dstOffset, (double)size, 0);
        if (CaptureScalarSnapshots)
            CopyEntries.Add((DispatchCount, srcOffset, dstOffset, size));
        DispatchCount++;
    }

    /// <summary>
    /// Overwrite a 4-byte int inside a snapshotted buffer of a dispatch's arguments (a
    /// queue-ordered writeBuffer - lands before the next replay's submit). The patch surface for
    /// parameterized replay; see <see cref="CaptureScalarSnapshots"/>.
    /// </summary>
    public void PatchScalarInt(int snapshotIndex, int byteOffset, int value)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var (_, buf, _) = ScalarSnapshots[snapshotIndex];
        var device = _accelerator.NativeAccelerator.NativeDevice
            ?? throw new InvalidOperationException("WebGPU device unavailable (lost or disposed).");
        device.Queue.WriteBuffer(buf, (ulong)byteOffset, BitConverter.GetBytes(value));
    }

    /// <summary>
    /// Rewrite the dstOffset of recorded copy entries in place (one interop crossing for the whole
    /// batch). Entry indices come from <see cref="CopyEntries"/>; offsets are BYTES (what
    /// copyBufferToBuffer takes). The replayed copies then write at the new destinations - the
    /// KV-cache-append case, where the destination row advances per decode token.
    /// </summary>
    public async Task PatchCopyDstOffsetsAsync(int[] entryIndices, double[] newDstOffsets)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (entryIndices.Length != newDstOffsets.Length)
            throw new ArgumentException("entryIndices and newDstOffsets must have equal length");
        await EnsureHelperLoadedAsync();
        SpawnJSRuntime.Instance.CallVoid("ilgpuWebGPUPlan.patchCopyDst", _plan, entryIndices, newDstOffsets);
    }

    /// <summary>
    /// Changes how many groups recorded launches have from the next replay on (one interop crossing for all of them). For a step whose work
    /// grows while everything else stays as it was recorded: record it with room for the most, and launch the groups that have something to do.
    /// </summary>
    /// <param name="entryIndices">The launches: <see cref="DispatchCount"/> before each was made.</param>
    /// <param name="groups">Their groups, from 0 to as many as were recorded. The kernel has to be explicitly grouped (<c>LoadStreamKernel</c>) and launched
    /// in one dimension with no more than 65,535 groups. The groups that are left out are the last ones, so what has nothing to do yet belongs there.
    /// <c>Grid.DimX</c> in the kernel stays the number that was recorded.</param>
    public async Task PatchGroupsAsync(int[] entryIndices, int[] groups)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (entryIndices.Length != groups.Length)
            throw new ArgumentException("entryIndices and groups must have equal length");
        for (int i = 0; i < groups.Length; i++)      // all of them before the first one is changed
        {
            if (!_groupsRecorded.TryGetValue(entryIndices[i], out int most))
                throw new ArgumentException($"entry {entryIndices[i]} is not a launch in one dimension", nameof(entryIndices));
            if (groups[i] < 0 || groups[i] > most)
                throw new ArgumentOutOfRangeException(nameof(groups), groups[i], $"entry {entryIndices[i]} was recorded with {most} groups");      // a kernel ends what lies beyond (WGSLKernelFunctionGenerator.SurplusGroupReturn)
        }
        await EnsureHelperLoadedAsync();
        SpawnJSRuntime.Instance.CallVoid("ilgpuWebGPUPlan.patchGroups", _plan, entryIndices, groups);
    }

    /// <summary>Record an encoder-level clearBuffer (zero-fill) - replays must re-zero, or kernels
    /// accumulate into stale prior-frame data.</summary>
    internal void RecordClear(GPUBuffer buffer, ulong offset, ulong size)
    {
        _plan.JSRef!.CallVoid("push", 2, buffer, (double)offset, (double)size, 0, 0, 0);
        DispatchCount++;
    }

    /// <summary>Take ownership of this dispatch's scalar-params buffers (moves + clears the list).</summary>
    internal void RetainScalarBuffers(List<GPUBuffer> buffers)
    {
        _retainedScalarBuffers.AddRange(buffers);
        buffers.Clear();
    }

    /// <summary>Take ownership of this dispatch's coalesced param buffers (moves + clears the list).</summary>
    internal void RetainCoalesceBuffers(List<GPUBuffer> buffers)
    {
        _retainedCoalesceBuffers.AddRange(buffers);
        buffers.Clear();
    }

    /// <summary>
    /// Short hash of the helper script's CONTENT (the same file, embedded), used as the import URL's <c>?v=</c>.
    /// </summary>
    /// <remarks>
    /// 🔴 A fixed URL let a browser keep running an OLD helper after the library changed: an ES module import is
    /// served from the HTTP cache like any other file. MEASURED 2026-09-30 in PMT's persistent Chromium profile -
    /// the page had <c>ilgpuWebGPUPlan</c> without the newly added <c>submitBatch</c>, and every WebGPU dispatch
    /// failed with "Cannot read properties of undefined (reading 'apply')". A real user's browser does the same
    /// after an upgrade. The assembly version cannot key it (local builds reuse one version, and a JS-only edit
    /// does not change the DLL's MVID); the content itself can.
    /// </remarks>
    internal static string HelperContentVersion => _helperContentVersion ??= ComputeHelperContentVersion();
    private static string? _helperContentVersion;
    private static string ComputeHelperContentVersion()
    {
        using var s = typeof(WebGPUDispatchPlan).Assembly.GetManifestResourceStream("SpawnDev.ILGPU.webgpuDispatchPlan.js");
        if (s == null) return "0";
        var hash = System.Security.Cryptography.SHA256.HashData(s);
        return Convert.ToHexString(hash, 0, 6).ToLowerInvariant();
    }

    /// <summary>True once wwwroot/webgpuDispatchPlan.js is loaded (it defines <c>globalThis.ilgpuWebGPUPlan</c>).</summary>
    internal static bool HelperLoaded { get; private set; }

    /// <summary>True when the loaded helper can build pipelines deferred (<see cref="Backend.WebGPUBackend.DeferPipelineBuilds"/>).</summary>
    internal static bool DeferAvailable { get; private set; }

    /// <summary>
    /// Loads the helper script if it can be. Called at accelerator creation so the plain-dispatch record batch
    /// (<see cref="Backend.WebGPUBackend.EnableDispatchBatching"/>) is available from the first dispatch; a host
    /// that cannot serve <c>_content/SpawnDev.ILGPU/</c> keeps the per-dispatch path instead of failing.
    /// </summary>
    internal static async Task TryLoadHelperAsync()
    {
        if (HelperLoaded) return;
        try
        {
            await EnsureHelperLoadedAsync();
            // Check the FUNCTION, not just the namespace object: an older helper defines ilgpuWebGPUPlan too.
            // WebGPUStream.SubmitBatch calls submitHeader (helper v5, the pinned-header submit) - an older helper has
            // only submitBatch, whose signature it no longer uses.
            using var plan = SpawnJSRuntime.Instance.GlobalThis?.JSRef?.Get<SpawnJSObjectReference?>("ilgpuWebGPUPlan");
            HelperLoaded = plan?.Has("submitHeader") == true;
            DeferAvailable = plan?.Has("createPipelineDeferred") == true;
        }
        catch (Exception ex)
        {
            _helperLoad = null;
            if (Backend.WebGPUBackend.VerboseLogging)
                Backend.WebGPUBackend.Log($"[WebGPU] dispatch helper not loaded - per-dispatch path: {ex.Message}");
        }
    }

    /// <summary>
    /// WORKAROUND for https://bugzilla.mozilla.org/show_bug.cgi?id=1870699: Firefox before 164 looks for finished GPU work every
    /// 100 ms only, and at every submit. The helper submits nothing again and again while somebody waits for the device.
    /// </summary>
    /// <param name="device">The device.</param>
    /// <param name="mode">0: on if this browser needs it; 1: on; 2: off.</param>
    /// <returns>True if it is on for the device.</returns>
    internal static bool HurryWaits(GPUDevice device, int mode = 0)
    {
        if (!HelperLoaded) return false;
        using var plan = SpawnJSRuntime.Instance.GlobalThis?.JSRef?.Get<SpawnJSObjectReference?>("ilgpuWebGPUPlan");
        return plan?.Has("hurryWaits") == true
            && SpawnJSRuntime.Instance.Call<GPUDevice, int, int>("ilgpuWebGPUPlan.hurryWaits", device, mode) == 1;
    }

    private static long _destroyedBytes;        // that no collection was seen for since
    internal static long DestroyedBytes => System.Threading.Interlocked.Read(ref _destroyedBytes);
    private static long _triedAt;               // how many those were when a collection did not come in time; 0: the last one came. They stay counted, for the browser still holds them: a phone that loads a model has no room for a second such load
    internal static int CollectWithinMs = 1500; // (tests: 0, and none comes in time)
    private static Task? _collecting;
    private static bool? _inWebKit;
    // Every browser on an iPhone or iPad is WebKit. Chrome names it too, and itself after it.
    internal static bool InWebKit => _inWebKit ??= OperatingSystem.IsBrowser() && SpawnJSRuntime.Instance.Get<string?>("navigator.userAgent") is { } agent
        && agent.Contains("AppleWebKit/") && !agent.Contains("Chrome/") && !agent.Contains("Chromium/");

    /// <summary>A buffer of ours was destroyed.</summary>
    internal static void Destroyed(long bytes) => System.Threading.Interlocked.Add(ref _destroyedBytes, bytes);

    /// <summary>
    /// Has the browser collect its garbage when so much was destroyed that the memory counts (<see cref="Backend.WebGPUBackend.CollectAfterDestroyedBytes"/>): WebKit gives the memory of a destroyed buffer back only when the bind groups that
    /// named it are collected. Called where the device is waited for, behind the work that was queued. One that does not come in time is tried again after a quarter as much. Null: there is nothing to do.
    /// </summary>
    internal static Task? CollectIfDue()
    {
        if (_collecting != null) return _collecting;
        if (!HelperLoaded || _destroyedBytes == 0 || (Backend.WebGPUBackend.CollectAfterDestroyedBytes ?? (InWebKit ? 128L << 20 : 0)) is not (> 0 and var limit) || _destroyedBytes < limit || _triedAt > 0 && _destroyedBytes < _triedAt + limit / 4) return null;
        return _collecting = CollectAsync();
        static async Task CollectAsync()
        {
            await Task.Yield();     // (the field is set before the end clears it)
            long bytes = DestroyedBytes; bool came = false;
            try
            {
                came = await SpawnJSRuntime.Instance.CallAsync<int, bool>("ilgpuWebGPUPlan.collectGroups", CollectWithinMs);
                if (Backend.WebGPUBackend.VerboseLogging) Backend.WebGPUBackend.Log($"[WebGPU] garbage {(came ? "" : "not ")}collected for {bytes >> 20} MB of destroyed buffers");
            }
            catch (Exception ex) { Backend.WebGPUBackend.Log($"[WebGPU] the garbage behind {bytes >> 20} MB of destroyed buffers was not collected: {ex.Message}"); }
            finally { if (came) Destroyed(-bytes); _triedAt = came ? 0 : bytes; _collecting = null; }
        }
    }

    /// <summary>
    /// Loads the dispatch helper script (<c>globalThis.ilgpuWebGPUPlan</c>) - the ONE supported way to get it.
    /// </summary>
    /// <remarks>
    /// ⚠️ Never <c>import()</c> <c>_content/SpawnDev.ILGPU/webgpuDispatchPlan.js</c> yourself. A different URL is a
    /// different module instance, and it re-registers the global: MEASURED 2026-09-30, a test that imported the
    /// file by its bare URL got an OLD copy from the HTTP cache, which replaced the library's copy and made every
    /// later WebGPU dispatch on the page fail ("Cannot read properties of undefined (reading 'apply')").
    /// </remarks>
    public static Task LoadHelperAsync() => EnsureHelperLoadedAsync();

    private static Task EnsureHelperLoadedAsync()
    {
        return _helperLoad ??= LoadAsync();
        static async Task LoadAsync()
        {
            // Resolve against the app base so the import works regardless of the calling module's URL.
            var baseUri = SpawnJSRuntime.Instance.AppBaseUri;
            Exception? urlFailure = null;
            if (!string.IsNullOrEmpty(baseUri))
            {
                var url = new Uri(new Uri(baseUri), "_content/SpawnDev.ILGPU/webgpuDispatchPlan.js?v=" + HelperContentVersion).ToString();
                try
                {
                    // JS.Import() routes through SpawnJSInterop.import (dynamic import()); the runtime's CallAsync
                    // would look up globalThis.import, which does not exist - import() is syntax, not a callable.
                    using var module = await SpawnJSRuntime.Instance.Import(url);
                    return;
                }
                catch (Exception ex) { urlFailure = ex; }
            }
            // No app base URL, or nothing served at it: a .NET WebAssembly console app under Node has no page and
            // does not deploy packages' _content files. Import the copy embedded in this assembly instead (the same
            // file; the helper has no imports of its own, so it runs as a data: module). Browsers take the URL above
            // first because a page's Content-Security-Policy may refuse data: scripts. Only reached when the URL
            // import did not run, so the global is registered once (see LoadHelperAsync's remarks).
            if (Backend.WebGPUBackend.VerboseLogging)
                Backend.WebGPUBackend.Log("[WebGPU] dispatch helper: loading the embedded copy ("
                    + (urlFailure != null ? $"the _content URL failed: {urlFailure.Message}" : "no app base URL") + ")");
            using var embedded = await SpawnJSRuntime.Instance.Import(EmbeddedHelperDataUrl());
        }
    }

    /// <summary>The embedded helper script as a <c>data:</c> module URL (the fallback when <c>_content/</c> is not served).</summary>
    private static string EmbeddedHelperDataUrl()
    {
        using var s = typeof(WebGPUDispatchPlan).Assembly.GetManifestResourceStream("SpawnDev.ILGPU.webgpuDispatchPlan.js")
            ?? throw new InvalidOperationException("SpawnDev.ILGPU.webgpuDispatchPlan.js is not embedded in SpawnDev.ILGPU");
        using var ms = new System.IO.MemoryStream();
        s.CopyTo(ms);
        return "data:text/javascript;base64," + Convert.ToBase64String(ms.GetBuffer(), 0, (int)ms.Length);
    }

    /// <summary>
    /// Replays the captured plan: ONE interop crossing encodes every dispatch into a fresh command
    /// encoder JS-side and submits it. Returns the number of dispatches encoded. The submit is
    /// fire-and-forget (queue-ordered after any prior writeBuffer input uploads); await the
    /// accelerator's <c>SynchronizeAsync()</c> to wait for completion before reading results.
    /// </summary>
    public async Task<int> ReplayAsync()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!IsSealed)
            throw new InvalidOperationException("Dispatch plan is still recording - call EndDispatchCapture() first.");
        await EnsureHelperLoadedAsync();
        var device = _accelerator.NativeAccelerator.NativeDevice
            ?? throw new InvalidOperationException("WebGPU device unavailable (lost or disposed).");
        // Submit any batched-but-unsubmitted accelerator work FIRST. A caller that refreshed the
        // captured input buffers via a KERNEL DISPATCH (e.g. a video pipeline's per-frame preprocess
        // into the stable input) has that dispatch sitting in the accelerator's pending encoder;
        // the plan's own submit below is a SEPARATE JS-side command buffer, so without this flush
        // the pending work would land AFTER the replay and the replay would read the PREVIOUS
        // frame's data (caught by the DA3 video-path stale-replay guard, 2026-07-03). writeBuffer
        // uploads (CopyFromCPU) were always safe - they are queue-ordered, not encoder-batched.
        _accelerator.FlushPendingCommands();
        // Batched submits - see the replay() comment in webgpuDispatchPlan.js. One command buffer for
        // the whole plan loses the device on a large graph.
        return SpawnJSRuntime.Instance.Call<GPUDevice, SpawnDev.SpawnJS.JSObjects.Array, int, bool, int>(
            "ilgpuWebGPUPlan.replay", device, _plan, SpawnDev.ILGPU.WebGPU.Backend.WebGPUBackend.MaxReplayPassesPerSubmit, SpawnDev.ILGPU.WebGPU.Backend.WebGPUBackend.BatchSinglePass);
    }

    /// <summary>
    /// Makes the form of this plan that can stop on the device and go on where it stopped; see <see cref="WebGPUStoppablePlan"/>.
    /// </summary>
    /// <remarks>
    /// Every kernel behind the first router is built a second time, with a check in front. The browser does that on its compile threads, so other
    /// work, <see cref="ReplayAsync"/> of this plan included, can go on until the task ends; kernels that another stoppable plan has built already
    /// are not built again. Measured on an RTX 2060: 2 to 3 seconds for 50 to 60 kernels of a language model.
    /// </remarks>
    /// <param name="stepWord">Its first element is the step word: -1 as long as nothing is missing.</param>
    /// <param name="routers">The entries of the dispatches that may write another number there, ascending.</param>
    public async Task<WebGPUStoppablePlan> MakeStoppableAsync(ArrayView<int> stepWord, params int[] routers)
    {
        ThrowIfUnusable();
        if (routers.Length == 0)
            throw new ArgumentException("A stoppable plan needs a router.", nameof(routers));
        for (int i = 0; i < routers.Length; i++)
        {
            if (routers[i] < 0 || routers[i] >= DispatchCount || i > 0 && routers[i] <= routers[i - 1])
                throw new ArgumentException($"The routers have to be entries of the plan (0 to {DispatchCount - 1}) in ascending order.", nameof(routers));
        }
        IContiguousArrayView word = stepWord;
        if (stepWord.Length < 1 || word.Buffer is not Backend.WebGPUMemoryBuffer { NativeBuffer.NativeBuffer: { } wordBuffer })
            throw new ArgumentException("The step word has to be in a buffer of this accelerator.", nameof(stepWord));

        await EnsureHelperLoadedAsync();
        var device = _accelerator.NativeAccelerator.NativeDevice
            ?? throw new InvalidOperationException("WebGPU device unavailable (lost or disposed).");
        var entries = (int[])routers.Clone();
        var stoppable = await SpawnJSRuntime.Instance.CallAsync<GPUDevice, SpawnDev.SpawnJS.JSObjects.Array, GPUBuffer, double, int[], SpawnJSObject>(
            "ilgpuWebGPUPlan.makeStoppable", device, _plan, wordBuffer, (double)word.IndexInBytes, entries);
        return new WebGPUStoppablePlan(_accelerator, this, stoppable, entries);
    }

    /// <summary>Throws if this plan is disposed or still recording.</summary>
    internal void ThrowIfUnusable()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!IsSealed)
            throw new InvalidOperationException("Dispatch plan is still recording - call EndDispatchCapture() first.");
    }

    /// <summary>
    /// Replays the captured plan with per-pass GPU timestamps (WebGPU 'timestamp-query') and returns
    /// a JSON string aggregating GPU time by pipeline label (the kernel name): <c>{"supported":true,
    /// "passes":N,"ops":N,"totalMs":x,"spanMs":x,"kernels":[{"label","ms","count","maxMs"},...],
    /// "dispatches":[{"label","ms","wg":[x,y,z]},...]}</c>: <c>kernels</c> sorted by total ms descending, <c>dispatches</c> one
    /// row per pass in plan order with its workgroup counts (5.4.53; which shape of a kernel is slow, e.g. a GEMM whose late
    /// small layers launch few workgroups; <c>ms</c> null for a pass without a valid duration, and the last pass has no row
    /// when the pass count is a multiple of 4096), or <c>{"supported":false,"reason":...}</c> when the device
    /// lacks the feature (the plan runs all the same). Runs the SAME dispatches as <see cref="ReplayAsync"/> (same validity
    /// contract) and waits for GPU completion internally - no separate SynchronizeAsync needed.
    /// Diagnostic path: per-pass timestampWrites add overhead; do not use it for frame timing.
    /// NOTE: Chrome quantizes GPU timestamps to 100us unless launched with
    /// --enable-webgpu-developer-features; totals telescope exactly either way, but fine per-kernel
    /// attribution wants the flag.
    /// </summary>
    public async Task<string> ReplayTimedAsync()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!IsSealed)
            throw new InvalidOperationException("Dispatch plan is still recording - call EndDispatchCapture() first.");
        await EnsureHelperLoadedAsync();
        var device = _accelerator.NativeAccelerator.NativeDevice
            ?? throw new InvalidOperationException("WebGPU device unavailable (lost or disposed).");
        _accelerator.FlushPendingCommands();   // same stale-input ordering contract as ReplayAsync
        var times = await SpawnJSRuntime.Instance.CallAsync<GPUDevice, SpawnDev.SpawnJS.JSObjects.Array, string>("ilgpuWebGPUPlan.replayTimed", device, _plan);
        if (times.StartsWith("{\"supported\":false", StringComparison.Ordinal))
        {
            // nothing to measure with, nothing was launched: the results are due all the same
            await ReplayAsync();
            await _accelerator.SynchronizeAsync();
        }
        return times;
    }

    /// <summary>
    /// JS-side timing of the most recent <see cref="ReplayAsync"/> on this page (any plan):
    /// EncodeMs = the JS re-encode loop, SubmitMs = <c>enc.finish()</c> + <c>queue.submit()</c>.
    /// GPU execution is NOT included - it completes asynchronously after the submit (await
    /// <c>SynchronizeAsync()</c> for that). Diagnostic accessor - two interop reads, call it only
    /// when instrumenting; the replay hot path records the numbers JS-side for free either way.
    /// </summary>
    public static (double EncodeMs, double SubmitMs) GetLastReplayTimings()
    {
        var encode = SpawnJSRuntime.Instance.Get<double?>("ilgpuWebGPUPlan.last.encodeMs") ?? -1;
        var submit = SpawnJSRuntime.Instance.Get<double?>("ilgpuWebGPUPlan.last.submitMs") ?? -1;
        return (encode, submit);
    }

    /// <summary>
    /// Releases the plan: returns retained scalar buffers to the accelerator's scalar pool,
    /// destroys retained coalesced buffers, and drops the JS plan array (releasing the recorded
    /// pipelines/bind groups to normal JS GC).
    /// </summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        var poolDevice = _accelerator.NativeAccelerator.NativeDevice;
        foreach (var buf in _retainedScalarBuffers)
        {
            // No device (accelerator already torn down) -> destroy rather than park it somewhere it
            // could be rented by a different device later.
            try
            {
                if (poolDevice != null) WebGPUAccelerator.ReturnPooledScalarBuffer(buf, poolDevice);
                else { buf.Destroy(); buf.Dispose(); }
            }
            catch { }
        }
        _retainedScalarBuffers.Clear();
        foreach (var buf in _retainedCoalesceBuffers)
        {
            try { buf.Destroy(); buf.Dispose(); } catch { }
        }
        _retainedCoalesceBuffers.Clear();
        try { _plan.Dispose(); } catch { }
    }
}
