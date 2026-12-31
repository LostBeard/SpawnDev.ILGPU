# WebGPU Dispatch-Plan Capture / Replay

*(Since 4.17.2-local.3; parameterized patch surface since 4.17.2-local.7. WebGPU backend only.)*

A dispatch plan records a fixed sequence of GPU dispatches once, then replays it many times while paying the per-dispatch command-encode and .NET->JS orchestration cost only at record time. It is the WebGPU twin of CUDA graph capture (`CudaStream.BeginCapture` / `EndCapture` / `CudaGraphExec.Launch`). The motivating case is a fixed-shape inference forward pass replayed across many steps or generations, where the per-dispatch host overhead dominates the actual GPU work.

## What it does

During a capture pass, every kernel dispatch the accelerator encodes is *also* recorded into a flat JS-side plan array as a tagged entry. Recorded entry kinds:

- **dispatch** - `[pipeline, bindGroup, x, y, z]`
- **copyBufferToBuffer** - encoder-level buffer copies (Concat assembly, coalesce gathers, device copies), which move data that earlier replayed dispatches recompute, so a replay must re-run them in order
- **clearBuffer** - zero-fill regions; a replay must re-zero these or kernels accumulate into stale prior-frame data

The dispatches still execute normally during capture. The plan additionally takes ownership of the per-dispatch `_scalar_params` buffers (they would otherwise return to the scalar pool and be overwritten by later dispatches) and the coalesced param buffers (they would otherwise be destroyed at flush).

`ReplayAsync()` re-encodes the whole plan with a **single .NET->JS interop crossing**: a JS loop (`wwwroot/webgpuDispatchPlan.js`) encodes each run of consecutive dispatches into one compute pass (each dispatch in a pass is its own usage scope, so the order holds; `WebGPUBackend.BatchSinglePass = false` gives each its own pass) and submits the result, splitting it into a new command buffer every `WebGPUBackend.MaxReplayPassesPerSubmit` passes (default 512). This removes the per-dispatch interop cost, which is the dominant term of a graph-executor forward on WebGPU, the same way `cuGraphLaunch` removes per-kernel launch prep on CUDA.

## Basic API

```csharp
using SpawnDev.ILGPU.WebGPU;

var accelerator = (WebGPUAccelerator)acc;

// Record: dispatch the fixed forward once. Dispatches execute normally AND are recorded.
WebGPUDispatchPlan plan = accelerator.BeginDispatchCapture();
// ... run the fixed sequence of kernel dispatches / device copies here ...
accelerator.EndDispatchCapture();   // seals the plan for replay

// Replay: one interop crossing re-encodes and submits every recorded dispatch.
for (int step = 0; step < steps; step++)
{
    // Write fresh input into the captured input buffer(s) before each replay.
    inputView.CopyFromCPU(freshInput);           // queue-ordered upload
    int encoded = await plan.ReplayAsync();       // returns the dispatch count
    await accelerator.SynchronizeAsync();         // wait before reading results
}

plan.Dispose();   // returns retained scalar buffers to the pool, destroys retained coalesce buffers
```

`BeginDispatchCapture()` returns the plan being recorded (also reachable via `accelerator.ActiveDispatchPlan`). `EndDispatchCapture()` seals it and hands ownership to the caller. `WebGPUDispatchPlan.DispatchCount` reports the number of recorded entries; `IsSealed` is true once `EndDispatchCapture()` sealed it.

`ReplayAsync()` returns the number of dispatches encoded. The submit is fire-and-forget (queue-ordered after any prior `writeBuffer` input uploads); `await accelerator.SynchronizeAsync()` to wait for GPU completion before reading results. Calling `ReplayAsync()` on a plan that is still recording throws `InvalidOperationException`.

Internally, `ReplayAsync()` first calls `FlushPendingCommands()`. A caller that refreshes the captured input buffers via a *kernel dispatch* (for example a video pipeline's per-frame preprocess into the stable input) has that dispatch sitting in the accelerator's pending encoder; the plan's own submit is a separate JS-side command buffer, so without the flush the pending work would land *after* the replay and the replay would read the previous frame's data. The same flush covers uploads: since 5.2.25 a small `CopyFromCPU` (up to 64 KiB) is also recorded in the pending batch rather than written immediately, and the flush submits it ahead of the replay.

## Parameterized replay (patch surface)

To replay a single captured plan across a moving loop variable (the LLM decode case: one plan, patched per token) instead of re-capturing, set `CaptureScalarSnapshots = true` on the plan *before* the capture pass:

```csharp
WebGPUDispatchPlan plan = accelerator.BeginDispatchCapture();
plan.CaptureScalarSnapshots = true;   // must be set before the recorded dispatches
// ... run the fixed sequence ...
accelerator.EndDispatchCapture();
```

When set, every recorded dispatch also snapshots what the host wrote for its arguments (the retained buffer plus the exact bytes written) into `ScalarSnapshots`, and every recorded copy logs `(EntryIndex, SrcOffset, DstOffset, Size)` into `CopyEntries`. A dispatch without any is absent from `ScalarSnapshots`.

The scalars of a dispatch share one buffer. A struct argument with a buffer of its own, and the dimensions of a 2D or 3D view, have one each (since 5.4.103; before, a value in a struct stayed as it was recorded, and nothing said so). So several snapshots can have the same `EntryIndex`.

- `ScalarSnapshots` is a `List<(int EntryIndex, GPUBuffer Buffer, byte[] Bytes)>`.
- `CopyEntries` is a `List<(int EntryIndex, ulong SrcOffset, ulong DstOffset, ulong Size)>`.

This is the discovery surface for parameterized replay: a driver captures **two** plans at two values of the loop variable (for example an LLM decode step at past-length P and P+1), diffs the snapshots to find every scalar byte and copy offset that depends on the variable, and then patches only those between replays. No per-consumer knowledge of the packed param layouts is required.

Three methods change a recorded plan before its next replay:

- **`PatchScalarInt(int snapshotIndex, int byteOffset, int value)`** - overwrites a 4-byte int inside one of the snapshotted buffers via a queue-ordered `writeBuffer` (it lands before the next replay's submit).
- **`PatchCopyDstOffsetsAsync(int[] entryIndices, double[] newDstOffsets)`** - rewrites the `dstOffset` of recorded copy entries in place, one interop crossing for the whole batch. Entry indices come from `CopyEntries`; offsets are in bytes. This is the KV-cache-append case, where the destination row advances per decode token. The two array arguments must be equal length (otherwise `ArgumentException`).
- **`PatchGroupsAsync(int[] entryIndices, int[] groups)`** - changes how many groups recorded launches have. For work that grows from step to step: record the step with room for the most, and launch only the groups that have something to do. An entry index is `plan.DispatchCount` before the launch. For explicitly grouped kernels launched in one dimension with up to 65,535 groups, and never more groups than were recorded; the last groups are the ones left out, so number the groups in such a way that those come last. `Grid.DimX` stays the recorded number.

Measured on SpawnDev.ILGPU.ML's qwen2.5-0.5b decode: 686 ms/token direct falls to 44.8 ms/token token-identical (patch 1.9 ms + plan 0.3 ms + GPU 23.3 ms).

## Timing helpers

Two diagnostic helpers measure replay cost. They are for instrumentation only.

- **`ReplayTimedAsync()`** replays the plan with a GPU timestamp (`timestamp-query`) at the start of every compute pass and the end of the last, then returns a JSON string aggregating GPU time by pipeline label (the kernel name): `{"supported":true,"passes":N,"ops":N,"totalMs":x,"spanMs":x,"kernels":[{"label","ms","count","maxMs"},...]}` sorted by total ms descending, or `{"supported":false,"reason":...}` when the device lacks the feature (the plan runs all the same, 5.4.99+). It runs the same dispatches as `ReplayAsync()` (same validity contract) and waits for GPU completion internally, so no separate `SynchronizeAsync()` is needed. The per-pass `timestampWrites` add overhead, so it is not for frame timing. Chrome quantizes GPU timestamps to 100 us unless launched with `--enable-webgpu-developer-features`; totals telescope exactly either way, but fine per-kernel attribution wants the flag.

- **`GetLastReplayTimings()`** (static) returns `(double EncodeMs, double SubmitMs)` for the most recent `ReplayAsync()` on the page (any plan): `EncodeMs` is the JS re-encode loop and `SubmitMs` is `enc.finish()` + `queue.submit()`. GPU execution is *not* included - it completes asynchronously after the submit (await `SynchronizeAsync()` for that). The replay hot path records these numbers JS-side unconditionally via `performance.now()`; the accessor costs two interop reads.

### Timing eager dispatches (no captured plan)

Code that dispatches kernels directly (a VAE decode, any one-off pipeline) has no plan to replay. For it, turn on
`WebGPUBackend.EnableDispatchTimestamps` (5.4.70+): every eager dispatch gets its own compute pass with begin / end
`timestampWrites`, resolved at the end of its batch and read back in the background. Drain the results:

```csharp
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.ILGPU.WebGPU.Backend;

WebGPUBackend.EnableDispatchTimestamps = true;
RunTheDecode();                                   // eager dispatches, as usual
WebGPUBackend.EnableDispatchTimestamps = false;
var report = await webgpuAccelerator.DrainDispatchTimestampsAsync();
Console.WriteLine(report);                        // per kernel: count, total, mean, max ms, share of the GPU time
foreach (var d in report.Dispatches)              // per dispatch, in order: kernel, group size, workgroups, GPU ns
    ...;
```

- Only where the device has `timestamp-query` (`report.Supported`), and only on the batched dispatch path (the default;
  not with `WebGPUBackend.EnableBindGroupCaching`).
- A profiling switch: a pass per dispatch plus a query set and a readback per batch. Leave it off otherwise. Changing it
  submits the open batch, so every batch is timed entirely or not at all.
- A drain submits pending work and returns the dispatches whose timestamps have been read back, in dispatch order,
  keeping the rest for the next drain. `waitForPending: true` (default) first waits for the work submitted before the
  call (on a backlogged GPU that takes as long as the work ahead of it); `false` returns at once. For a long run, drain
  periodically with `waitForPending: false` and once more with the default at the end.
- Chrome quantizes the timestamps to 100 us unless it runs with `--enable-webgpu-developer-features`, so a short
  dispatch can read 0 there; the kernels that matter in a slow pipeline are far longer.

## Plans that stop on the device

Some work rarely needs something that only the host can bring: a mixture-of-experts model, for example, when an expert is not on the device. Reading
back after every layer to find out would cost far more than the work. A stoppable plan finds out on the device:

```csharp
await accelerator.EnableStoppablePlansAsync();                  // before the kernels are loaded

using var step = accelerator.Allocate1D(new[] { -1 });          // -1: nothing is missing
var plan = accelerator.BeginDispatchCapture();
for (int layer = 0; layer < layers; layer++)
{
    routers.Add(plan.DispatchCount);                            // the entry of the router that comes now
    route(1, step.View, ...);                                   // writes `layer` into step[0] if something is missing and step[0] is -1
    RunLayer(layer);
}
accelerator.EndDispatchCapture();

using var stoppable = await plan.MakeStoppableAsync(step.View, routers.ToArray());
for (int entry = 0; ;)
{
    await stoppable.ReplayFromAsync(entry);
    await accelerator.SynchronizeAsync();
    int stopped = (await step.CopyToHostAsync<int>())[0];
    if (stopped < 0) break;                                     // it ran to the end
    BringWhatIsMissing(stopped);
    step.View.CopyFromCPU(new[] { -1 });
    entry = routers[stopped];                                   // the router runs again, then what is behind it
}
```

Behind the first router every kernel is a second build of itself with one check in front, and copies and clears are small kernels with the same check.
After a stop they all do nothing. 1,200 checks cost about 1 ms on an RTX 2060. The second builds take a few seconds for a large model, on the browser's
compile threads; ordinary work, plain replays of the plan included, goes on meanwhile. `PatchScalarInt`, `PatchCopyDstOffsetsAsync` and `PatchGroupsAsync` of the plan count
for its stoppable form too.

A router runs twice when it stops the plan, so it has to give the same results again. Copies and clears behind the first router need buffers that a
kernel can bind, as those of `Allocate1D` are.

## The CUDA graph capture parallel

The desktop equivalent lives in the forked `ILGPU.Runtime.Cuda` surface: `CudaStream.BeginCapture()` records a sequence of kernel launches into a `CudaGraph` (`EndCapture()`), which `Instantiate()`s to a `CudaGraphExec` that `Launch(stream)`s with a single `cuGraphLaunch`, collapsing per-kernel host dispatch overhead. `Accelerator.WithDefaultStream(stream)` reroutes `*StreamKernel` launches onto a capturable stream so they get captured without any per-call-site change. The proof (`SpawnDev.ILGPU.DemoConsole/CudaGraphCaptureProof.cs`) shows the same validity model as the WebGPU plan: capture records but does *not* execute, only the replays count; the captured kernel reads its per-step value (token id / KV position) from a stable-pointer device buffer whose address is fixed at capture time, and the host mutates that buffer's contents between replays. WebGPU's `PatchScalarInt` / `PatchCopyDstOffsetsAsync` fill the same per-replay-update role on the browser side.

**Threads.** The thread that begins a recording ends it, without an `await` between the two that could go on elsewhere. Until then it cannot allocate, wait for a stream, read back or page-lock: that throws an
`InvalidOperationException` (the driver itself would end the process), and what it disposes is released after the recording. Other threads can do all of it, on the same accelerator and on others, and what they launch stays out of the
graph: `WithDefaultStream` counts for the flow that opened it. `CudaStreamCaptureMode.Global` is the same as `ThreadLocal` since 5.4.103.

### Changing single operations between replays

A step that is the same every time except for a position, a length or the place it writes to can still be replayed. Record it with its operations and give the ones that change something else before each replay:

```csharp
stream.BeginCapture(CudaStreamCaptureMode.ThreadLocal, keepOperations: true);
RunStep(stream, position);
using CudaGraph graph = stream.EndCapture();
using CudaGraphExec exec = graph.Instantiate();

CudaGraphOperation launch = graph.Operations[0], copy = graph.Operations[1];   // in the order they were issued
byte[] arguments = launch.Arguments.ToArray();
BitConverter.TryWriteBytes(arguments.AsSpan(offset), position + 1);
exec.SetLaunch(launch, arguments);                                            // or SetLaunch(launch, gridDim, arguments)
exec.SetCopy(copy, copy.Target + rowBytes, copy.Source, copy.LengthInBytes);
exec.Launch(stream);
```

- To find `offset`, record the step twice with two values of what changes, and compare the arguments of the operations at the same place of both lists. Compare addresses (a view that moves on) as 64 bit values.
- A change counts for replays that are launched after it. Those launched before keep what they had, also when they have not run yet.
- The graph has to stay alive as long as operations are changed. A kernel cannot be replaced by another one, and fills cannot be changed.
- A copy between overlapping ranges is recorded in several parts, and each is an operation of its own.
- `CudaGraphExec.SupportsChanges` is false when the driver is too old for this.

## Validity contract and when not to use it

A replay re-runs the captured dispatches against the **same** buffers with the **same** parameters (except for the explicit patches above). It is correct only when every buffer the plan's bind groups reference is still alive and still plays the same role. Concretely:

- Capture under a **stable-buffer regime**: pre-warmed pool, stable param slots, no mid-forward buffer recycling.
- Capture at a **fixed input shape**. The plan records a fixed dispatch sequence with fixed buffer bindings and fixed dispatch dimensions; a different shape needs a different plan.
- **Write fresh input into the captured input buffer(s) before each replay.** The bindings are fixed; only the contents of the input buffers change between replays.
- **Do not interleave non-replay work that recycles those buffers** between replays.
- **Bind-group caching must be OFF during capture.** A cache hit rewrites its owned scalar buffer, which would retroactively corrupt earlier plan entries. `BeginDispatchCapture()` enforces this by throwing if `WebGPUBackend.EnableBindGroupCaching` is true.

`Dispose()` releases the plan: it returns the retained scalar buffers to the accelerator's scalar pool, destroys the retained coalesced buffers, and drops the JS plan array (releasing the recorded pipelines and bind groups to normal JS GC).

## Measured results

- SpawnDev.ILGPU.ML DAv3-5D on RTX 4070 hardware Dawn: direct forward 18.9 s falls to a 99.5 ms/frame replay, bit-exact (maxAbsDiff = 0), 2515 ops - 190x, at 1.36x of ORT-Web's 73 ms warm.
- qwen2.5-0.5b decode (patch surface): 686 ms/token falls to 44.8 ms/token, token-identical.
