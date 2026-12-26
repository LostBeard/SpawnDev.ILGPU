# Backends

SpawnDev.ILGPU supports multiple backends for running ILGPU kernels. In the browser, three backends (WebGPU, WebGL, Wasm) bring GPU compute to Blazor WebAssembly. On desktop and server, ILGPU's native Cuda, OpenCL, and CPU backends are available. The same kernel code and async extensions work across all backends.

## Overview

### Browser Backends

| | 🎮 **WebGPU** | 🖼️ **WebGL** | 🧊 **Wasm** |
|---|---|---|---|
| **Executes on** | GPU | GPU | Web Workers |
| **Transpiles to** | WGSL | GLSL ES 3.0 | WebAssembly binary |
| **Technique** | Compute shader | Transform Feedback | Multi-worker |
| **Blocking** | Non-blocking | Non-blocking | Non-blocking |
| **Shared Memory** | ✅ | ❌ | ✅ |
| **Group.Barrier()** | ✅ | ❌ | ✅ |
| **Dynamic Shared Memory** | ✅ | ❌ | ✅ |
| **Atomics** | ✅ | ❌ | ✅ |
| **ILGPU Algorithms** | ✅ RadixSort, Scan, Reduce, Histogram | ⚠️ Host RadixSort (all key types incl. Half) + Scan + Reduce (multi-dispatch); no in-kernel group ops | ✅ RadixSort, Scan, Reduce, Histogram |
| **Subgroups (`Warp.*`)** | ✅ with the `subgroups` adapter feature | ❌ | ✅ Emulated (`WarpSize` 8) |
| **64-bit (f64/i64)** | ✅ Emulated | ✅ Emulated | ✅ Native |
| **Browser support** | Chrome/Edge 113+, Firefox 141+ (Windows), Safari 26+ | All modern browsers | All modern browsers |

### Desktop/Server Backends

| | 🚀 **Cuda** | 🔧 **OpenCL** | 🐢 **CPU** | ⚡ **Velocity** |
|---|---|---|---|---|
| **Executes on** | NVIDIA GPU | NVIDIA/AMD/Intel GPU | CPU cores | CPU cores (SIMD) |
| **Transpiles to** | PTX | OpenCL C | — (interpreted) | vectorized .NET IL (`Vector128<T>`) |
| **Shared Memory** | ✅ | ✅ | ✅ | ✅ |
| **Atomics** | ✅ | ✅ | ✅ | ✅ |
| **64-bit** | ✅ Native | ✅ Native | ✅ Native | ✅ Native |
| **Packed 4-bit store** | ✅ | ✅ | ❌ fail-loud | ✅ |
| **Requirement** | NVIDIA GPU + driver | OpenCL 2.0+ or 3.0 GPU | None (explicit: `builder.CPU()`) | None (default CPU backend) |

**Auto-selection priority (browser):** WebGPU -> WebGL -> Wasm
**Auto-selection priority (desktop):** Cuda -> discrete OpenCL GPU -> integrated OpenCL GPU -> other OpenCL devices -> Velocity -> CPU. Devices are ranked by kind, not reported memory (integrated GPUs and OpenCL CPU runtimes report system RAM), so a hybrid laptop gets its discrete GPU. See [Device ranking](capabilities-and-backend-selection.md#device-ranking-devicepreference).

> **CUDA extras:** The CUDA backend also provides access to NVIDIA-specific libraries: nvJPEG (image encode/decode), cuRand (random numbers), cuBLAS (linear algebra), cuFFT (FFT), and NVML (device monitoring). See [CUDA Libraries](cuda-libraries.md).

## Automatic Backend Selection

### Recommended: Unified Async Pattern

The async pattern works on **all platforms** — both browser and desktop. This is the recommended approach for cross-platform code:

```csharp
using global::ILGPU;
using global::ILGPU.Runtime;
using SpawnDev.ILGPU;

// Works in Blazor WASM, Console, WPF, ASP.NET — everywhere
using var context = await Context.CreateAsync(builder => builder.AllAcceleratorsAsync());
using var accelerator = await context.CreatePreferredAcceleratorAsync();

// ... load kernel, dispatch ...

await accelerator.SynchronizeAsync();                // Waits for GPU completion (no data transfer)
var results = await bufC.CopyToHostAsync<float>();   // The only GPU→CPU data transfer path
```

`AllAcceleratorsAsync()` automatically detects the environment:
- **Browser:** Registers WebGPU, WebGL, and Wasm (no CPU accelerator: the browser builds have no threads and the CPU backends are not tested there)
- **Desktop:** Registers Cuda, OpenCL, and Velocity, the SIMD CPU backend (browser backends are skipped; the plain CPU accelerator is no longer registered)

`CreatePreferredAcceleratorAsync()` picks the best available backend on either platform.

> **Why async?** Browser backends (Blazor WASM) **require** async — the single-threaded environment will deadlock on synchronous calls. Desktop backends **support both** sync and async, with async extensions gracefully falling back to synchronous ILGPU calls. Therefore, **async is always recommended** for maximum portability.

### Desktop-Only: Synchronous Pattern

If you're certain your code will **never** run in a browser, you can use ILGPU's standard synchronous API:

```csharp
// Desktop only - the synchronous Synchronize()/GetAsArray1D() below THROW NotSupportedException in Blazor WASM
using SpawnDev.ILGPU;   // GetBestDevice

using var context = Context.Create(builder => builder.AllAccelerators());
using var accelerator = context.GetBestDevice()   // CUDA > discrete GPU > integrated GPU > CPU
    .CreateAccelerator(context);
// (ILGPU's context.GetPreferredDevice(preferCPU: false) sorts by memory only and can pick an
//  integrated GPU or Intel's OpenCL CPU runtime over a discrete GPU.)

// ... load kernel, dispatch ...

accelerator.Synchronize();  // Desktop: blocks until GPU done. Browser: THROWS NotSupportedException — use `await accelerator.SynchronizeAsync()` to wait, or `accelerator.Flush()` to submit without waiting
var results = bufC.GetAsArray1D();  // Synchronous readback — desktop only (sync GPU->CPU read THROWS on browser; use `await bufC.CopyToHostAsync()`)
```

### Capability-Gated Selection

`CreatePreferredAccelerator(requirements)` filters out backends that can't run a given kernel before they get picked. Use this when your kernel relies on features that aren't universal — atomics (no WebGL), native f64 (no WebGPU/WebGL), 64-bit atomics (no WebGL, no OpenCL without `cl_khr_int64_base_atomics`), etc.:

```csharp
using SpawnDev.ILGPU;

using var accelerator = context.CreatePreferredAccelerator(
    new AcceleratorRequirements
    {
        RequiresAtomics = true,        // rules out WebGL
        RequiresFloat64Native = true,  // rules out WebGPU + WebGL
    });
// On desktop: CUDA > discrete OpenCL GPU > integrated OpenCL GPU > other OpenCL > CPU
// On browser with the above combo: only Wasm survives (use CreatePreferredAcceleratorAsync
// in the browser - the Wasm and WebGPU accelerators can only be created asynchronously)
// Throws NotSupportedException with a diagnostic message if nothing matches
```

The flag set mirrors the per-backend feature matrix below. See [capabilities-and-backend-selection.md](capabilities-and-backend-selection.md) for the full list of flags, the `EnumerateCompatibleDevices` / `Satisfies` companion methods, and the `UnsupportedKernelFeatureException` runtime safety net for cases where a kernel pins to a specific backend.

## WebGPU Backend

The fastest backend. Uses GPU compute shaders via the WebGPU API, transpiling kernels to WGSL.

### Setup

```csharp
using ILGPU;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.WebGPU;

using var context = await Context.CreateAsync(builder => builder.WebGPU());
var devices = context.GetWebGPUDevices();

if (devices.Count > 0)
{
    using var accelerator = await devices[0].CreateAcceleratorAsync(context);
    // Use accelerator...
}
```

### Configuration Options

Use `WebGPUBackendOptions` to configure the transpiler:

```csharp
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.WebGPU.Backend;

// Default: Dekker f64 emulation (good precision, fast)
var options = new WebGPUBackendOptions();

// Ieee f64 emulation (every operation bit-identical to .NET)
var options = new WebGPUBackendOptions { F64Emulation = F64EmulationMode.Ieee };

// Disable f64 emulation (double → float, max performance)
var options = new WebGPUBackendOptions { F64Emulation = F64EmulationMode.Disabled };

using var accelerator = await devices[0].CreateAcceleratorAsync(context, options);
```

### Features

- **Compute shaders** — full GPU compute via `@compute @workgroup_size`
- **Shared memory** — `SharedMemory.Allocate<T>()` maps to `var<workgroup>`
- **Barriers** — `Group.Barrier()` maps to `workgroupBarrier()`, `storageBarrier()`, both or none: each makes the whole group wait, and orders shared memory or the buffers. The compiler looks at the memory used before and after the barrier
- **`MemoryFence`** (since 5.4.101) — WGSL has barriers, which wait for the whole group, and no fence. In a kernel without atomics a fence has no effect that a thread could see, and is left out. In one with atomics it is written as a barrier; where only some
  threads of a group get to it, the kernel is refused with an `UnsupportedKernelFeatureException`
- **Atomics** — `Atomic.Add`, `Atomic.Min`, `Atomic.Max`, `Atomic.CompareExchange`
- **ILGPU Algorithms** — RadixSort, Scan, Reduce, Histogram, and other algorithm extensions are fully supported and tested (including large-scale sorts up to 4M+ elements). Use `CreateRadixSortPairs<TKey, TValue>()`, `CreateScan()`, `CreateReduce()`, etc. the same way as on desktop backends
- **Subgroups** - `Group.Broadcast`, `Warp.Shuffle` / `ShuffleXor` / `ShuffleUp` / `ShuffleDown` (when the adapter exposes the `subgroups` feature; `WebGPUBackendOptions.ForceDisableSubgroups` turns them off)
- **Dispatch batching** - plain dispatches, GPU copies, clears and uploads up to 64 KiB are recorded and submitted with one .NET to JS crossing per submit (`WebGPUBackend.EnableDispatchBatching`, default on). If you also submit your own WebGPU work on the same device, call `accelerator.FlushPendingCommands()` first, or your submit runs before ILGPU's pending work
- **Dispatch-plan capture / replay** - record a fixed dispatch sequence once and replay it with one interop crossing ([guide](dispatch-plan-capture-replay.md))
- **Auto-detected extensions** — probes adapter for `shader-f16`, `subgroups`, `timestamp-query`, etc.
- **Device loss detection** — monitors `device.lost` promise; `IsDeviceLost` property and `DeviceLost` event fire on unexpected GPU device loss (driver crash, GPU reset, VRAM exhaustion). Subsequent dispatch/synchronize calls throw `InvalidOperationException` with a clear message

### ILGPU Algorithms (WebGPU)

The WebGPU backend fully supports ILGPU.Algorithms, including RadixSort, Scan, Reduce, and Histogram. All algorithm tests pass in the browser test suite. Example:

```csharp
using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.RadixSortOperations;

var radixSort = accelerator.CreateRadixSortPairs<float, Stride1D.Dense, int, Stride1D.Dense, AscendingFloat>();
var tempSize = accelerator.ComputeRadixSortPairsTempStorageSize<float, int, AscendingFloat>(keys.Length);
using var tempBuf = accelerator.Allocate1D<int>(tempSize);

radixSort(stream, keys.View, values.View, tempBuf.View);
await accelerator.SynchronizeAsync();
```

### Important: Buffer Copy Behavior

Synchronous GPU->CPU copies (`CopyToCPU`, `GetAsArray1D`, and `CopyTo` into host memory) throw `NotSupportedException` on WebGPU because GPU readback requires an async `mapAsync` call. Use `CopyToHostAsync` instead.

GPU->GPU copies work in both directions - `dst.CopyFrom(src)` and (5.3.4+) `src.CopyTo(dst)` - and use the native `CopyBufferToBuffer` command, ordered after the kernels that produced the source. See [Memory & Buffers](memory-and-buffers.md#cross-backend-buffer-operations-reference) for the full compatibility table.

### Browser Support

Chrome/Edge 113+ (desktop), Chrome 121+ (Android), Firefox 141+ (Windows; macOS on Apple Silicon from 145), Safari 26+. Status changes quickly; see the [gpuweb implementation status](https://github.com/gpuweb/gpuweb/wiki/Implementation-Status).

## WebGL Backend

Universal GPU backend that works in virtually every modern browser. Transpiles kernels to GLSL ES 3.0 vertex shaders and uses Transform Feedback for GPU compute.

### Setup

```csharp
using ILGPU;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.WebGL;

using var context = await Context.CreateAsync(builder => builder.WebGL());
var devices = context.GetWebGLDevices();

if (devices.Count > 0)
{
    using var accelerator = devices[0].CreateAccelerator(context);
    // Use accelerator...
}
```

### Configuration Options

```csharp
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.WebGL.Backend;

// Default: Dekker f64 emulation
var options = new WebGLBackendOptions();

// Ieee f64 emulation (every operation bit-identical to .NET)
var options = new WebGLBackendOptions { F64Emulation = F64EmulationMode.Ieee };

using var accelerator = devices[0].CreateAccelerator(context, options);
```

### Architecture

The WebGL backend is unique — all GL calls are dispatched to a dedicated Web Worker via `glWorker.js`. This keeps the main thread responsive even during intensive GPU compute.

Buffers persist as **GPU-resident textures** in the worker. Kernel dispatch sends buffer references (not data) — no `ArrayBuffer` transfers occur per dispatch. Data only moves to the CPU when explicitly requested via `CopyToHostAsync()`.

### Limitations

- **No shared memory** — GLSL ES 3.0 vertex shaders don't support workgroup memory
- **No atomics** — not available in the vertex shader stage  
- **No barriers** — no workgroup synchronization
- **Group communication runs only in one-thread groups** - `SharedMemory.Allocate`, `Group.Barrier` and `Group.Broadcast` compile (a kernel that is only loaded on WebGL, or launched with one thread per group, works: the private array is the group's memory, the barrier waits for nobody), but a launch with more than one thread per group throws `UnsupportedKernelFeatureException` naming the feature. Dynamic shared memory (`SharedMemory.GetDynamic`) fails to load. The group index model itself (`Grid.Idx` / `Group.Idx` / `Grid.Dim` / `Group.Dim` in X, Y and Z, any group size) runs.
- **No sync GPU->CPU** - `CopyToCPU`/`GetAsArray1D` (and `CopyTo` into host memory) throw `NotSupportedException`. Use `CopyToHostAsync`. GPU->GPU `CopyFrom` / `CopyTo` work.
- **One element per store in a thread** - Transform Feedback captures what each vertex writes, and with it the address of every store *(since 5.4.7)*. So stores at computed indices (`out[index[i]] = ...`), several stores per thread and conditional stores work. What does not is ONE store that writes several elements in one thread, such as a store in a loop over elements: the dispatch fails with an error that names the output. Declare `RequiresScatterStores = true` for such a kernel to filter WebGL at selection time
- **No in-kernel group/warp ops** - `Group.ExclusiveScan`/`InclusiveScan`/`AllReduce`/`Reduce` and the `Warp` equivalents need shared memory + barriers, which the vertex-shader model lacks. Calling them in a kernel throws `UnsupportedKernelFeatureException` at compile time (rather than silently returning 0). Use the host-level algorithms below instead, or declare `RequiresSharedMemory = true` on `AcceleratorRequirements` to filter WebGL at selection time.

### ILGPU Algorithms

Despite having no shared memory, atomics, or barriers, WebGL supports the **host-level** algorithm extensions via shared-memory-free multi-dispatch emulation (the draw-call boundary between passes acts as the global barrier):

- **`RadixSort`** - `CreateRadixSort` / `CreateRadixSortPairs`, all key types (`int`/`uint`/`float`/`long`/`double`/`Half`), keys-only and pairs, ascending/descending, power-of-two and arbitrary counts, up to 4M elements. Uses a render-to-texture GPGPU scatter (1-bit stable split per pass); `Half` keys sort via an unpacked-f32 working representation since the whole-texel scatter can't move a sub-texel `Half`.
- **`CreateScan`** - Hillis-Steele multi-pass scan (log2(N) element-wise passes, ping-pong buffers).
- **`CreateReduction`** (and the `Reduce` / `ReduceAsync` extensions built on it) - multi-pass pairwise reduction.

These are used the same way as on desktop backends. (The in-kernel `GroupExtensions` group/warp scan & reduce above are a *different*, unsupported API - those throw.)

### Browser Support

All modern browsers — Chrome, Edge, Firefox, Safari, mobile browsers.

## Wasm Backend

Compiles kernels to native WebAssembly binary modules and dispatches them across Web Workers for parallel CPU execution.

### Setup

```csharp
using ILGPU;
using SpawnDev.ILGPU;
using SpawnDev.ILGPU.Wasm;

using var context = await Context.CreateAsync(builder => builder.Wasm());
var devices = context.GetDevices<WasmILGPUDevice>();

if (devices.Count > 0)
{
    using var accelerator = await devices[0].CreateAcceleratorAsync(context);
    // Use accelerator...
}
```

### Features

- **Multi-worker dispatch** — distributes work across all available CPU cores
- **Native 64-bit** — `double` and `long` work natively (no emulation needed)
- **Shared memory** — uses `SharedArrayBuffer` for zero-copy data sharing
- **Group.Barrier()** — full workgroup barrier synchronization across Web Workers
- **Dynamic shared memory** — runtime-sized workgroup memory via `SharedMemory.GetDynamic()`
- **Group.Broadcast** - intra-group value sharing
- **Subgroups (emulated)** - `Warp.Shuffle` / `ShuffleXor` / `ShuffleUp` / `ShuffleDown` with `Warp.WarpSize = 8`, lowered to a shared-memory exchange (there are no hardware warps), verified against the CPU backend
- **Pipelined dispatch** - a barrier-free dispatch of at most `WasmAccelerator.NonBarrierMinItemsPerWorker` items (65536) goes to a pipeline worker without waiting for the dispatches ahead of it, so the host prepares dispatch N+1 while the worker runs dispatch N; results are identical to the serialized path (`WasmAccelerator.EnablePipelinedDispatch`, default on). Larger flat grids split across workers, one per 65536 items
- **Item loop in the module** - a kernel without barriers exports `kernel_range`, which runs a worker's whole share of the items in one call; the worker's JS no longer calls the kernel once an item. `WasmBackend.KernelLoopInModule` (default on) turns it off for a comparison: read when a kernel is compiled and at every dispatch.
- **Persistent workers** - the worker pool and the shared linear memory are created once per tab and reused across accelerators, so compiled modules stay warm
- **Atomics** — supported via `SharedArrayBuffer`
- **ILGPU Algorithms** — RadixSort, Scan, Reduce, and Histogram are fully supported with full `hardwareConcurrency` multi-worker barrier synchronization. The Wasm backend uses fiber-based phase dispatch with pure spin barriers, per-thread scratch memory, and an in-Wasm phase dispatcher that eliminates JS-Wasm boundary crossings between phases
- **SIMD128 (v128) auto-vectorization** *(4.15.0+)* — per-lane kernels are automatically vectorized to WebAssembly SIMD128, which the backend requires *(since 5.4.96)*; a kernel that cannot be vectorized runs its scalar version. Covers the full numeric tier (f32/i32/f64/i64) across elementwise code, loops, divergent control flow (diamonds, masked stores, chained/nested selects, divergent loops), gather/scatter, and the full f32/f64 math surface. Additive and bit-exact to the scalar path. See **[Wasm SIMD128](wasm-simd.md)**.

### Limitations

- **No sync GPU->CPU** - `CopyToCPU`/`GetAsArray1D` (and `CopyTo` into host memory) throw `NotSupportedException`. Use `CopyToHostAsync`. GPU->GPU `CopyFrom` / `CopyTo` work and are queued behind the kernels that produce the source.

### Requirements: SharedArrayBuffer and SIMD

The page must be cross-origin isolated (COOP/COEP headers), because the workers share memory through `SharedArrayBuffer`. The demo includes `coi-serviceworker.js` which handles this automatically. The browser must have WebAssembly SIMD (every current one does). Where one of them is missing there is no Wasm device: `WasmILGPUDevice.UnsupportedReason` says which, and backend selection goes on to the next backend.

### Browser Support

All modern browsers that support Blazor WebAssembly.

## Desktop Backends (Cuda, OpenCL, CPU & Velocity)

When running outside the browser (console apps, WPF, ASP.NET, etc.), SpawnDev.ILGPU uses ILGPU's native Cuda and OpenCL backends automatically. These are registered by the standard `builder.AllAccelerators()` call.

### Setup

```csharp
// Recommended: use the unified async pattern (same as Blazor WASM)
using var context = await Context.CreateAsync(builder => builder.AllAcceleratorsAsync());
using var accelerator = await context.CreatePreferredAcceleratorAsync();

// Lists all detected devices
foreach (var device in context)
    Console.WriteLine($"{device.Name} ({device.AcceleratorType})");
```

### Cuda

- Requires an NVIDIA GPU with a supported driver
- Uses PTX intermediate representation
- Best performance for NVIDIA hardware
- Full ILGPU feature support (shared memory, atomics, warp ops)

### OpenCL

- Supports NVIDIA, AMD, and Intel GPUs
- Uses OpenCL C kernel language
- OpenCL 2.0+ and OpenCL 3.0 devices are supported
- NVIDIA GPUs with OpenCL 3.0 drivers are now compatible — the `GenericAddressSpace` requirement that previously blocked these devices has been relaxed
- **Sub-groups:** a warp is a sub-group. A device without sub-groups (NVIDIA's driver) has warps of one thread: `Warp.WarpSize` is 1, and shuffles, broadcasts, reductions and scans of a warp give the thread its own value.
  `AppContext.SetSwitch(CLAccelerator.NoSubGroupsSwitch, true)` before an accelerator is created makes any OpenCL device such a one, for a test
- **Shuffles** of a warp are extensions of their own: `cl_intel_subgroups`, or `cl_khr_subgroup_shuffle` and `cl_khr_subgroup_shuffle_relative`. AMD's driver has sub-groups but no shuffles (seen in the list of its ROCm 5.3 for Radeon RX 560 and RX 6700):
  `Warp.Shuffle` is refused there, reductions, scans and broadcasts of a warp work (with operations of your own since 5.4.101). `CLAccelerator.NoSubGroupShuffleSwitch` makes any device such a one
- **Mesa's driver (Rusticl), and others without the optional parts of OpenCL 3.0** (since 5.4.101): without C11 atomics, pointers without a named address space and work-group functions ILGPU writes other code. Atomics on 64 bits are refused with
  a `CapabilityNotSupportedException`. Tested with Mesa 26.2 on a processor, where the device appears only with `RUSTICL_ENABLE=llvmpipe` and doubles only with `RUSTICL_FEATURES=fp64` (for graphics cards see Mesa's documentation). With the `libclc` of Ubuntu 26.04, about
  which Mesa prints a warning, `Sin`, `Cos`, `Tan` and `FusedMultiplyAdd` do not compile and most functions of `double` crash its compiler; it also regroups products with constants, so that the last digit of `x * 3 * 7` can differ.
  That version crashes when several threads launch at the same time, each on a stream of its own (one stream for all of them works), and can compile a kernel with very tangled control flow wrongly
- PoCL (OpenCL on the processor) up to 7.2: a `Group.Barrier()` that all threads of a group skip (`if (flag) Group.Barrier();`) makes a following group reduction, scan or broadcast wrong. PoCL's development version is right. Put
  the barrier outside the condition, or another one after it. ILGPU's own algorithms have no such barrier.

### Velocity (Desktop, SIMD CPU)

The CPU backend that does real work. It compiles kernels like the GPU backends (vectorized IL over `Vector128<T>`, four lanes per warp) and runs them on all cores, with shared memory, barriers (a group with barriers runs as a team, one thread per warp), atomics, warp shuffles, the ILGPU Algorithms, 1D/2D/3D grids and groups of up to 256 threads, and the whole low-precision type tier. It is **the default CPU backend**: `AllAccelerators()` / `AllAcceleratorsAsync()` register it instead of the plain CPU accelerator (32-bit processes keep the plain one; the browser registers no CPU accelerator).

```csharp
using ILGPU.Runtime.Velocity;

using var context = Context.Create(b => b.Velocity(VelocityDeviceType.Vector128).EnableAlgorithms());
using var accelerator = context.CreateVelocityAccelerator(0);
```

`GetBestDevice()` ranks it below every GPU backend and above the plain CPU backend. Full documentation, measurements and limits: **[velocity.md](velocity.md)**.

### CPU (Desktop)

The debugging CPU backend (no longer registered by `AllAccelerators()`: add it with `builder.DefaultCPU()` / `builder.CPU()`). Multi-threaded CPU accelerator: runs kernels as .NET code on ILGPU's own worker threads, one simulated multiprocessor per thread. Kernels without barriers or warp operations run each group's lanes in a plain loop. Useful as a reference or for machines without GPU drivers. Full ILGPU feature support (shared memory, barriers, atomics). Not available in the browser - use the Wasm backend for off-main-thread compute in Blazor.

```csharp
using ILGPU;
using ILGPU.Runtime.CPU;

using var context = Context.Create(b => b.CPU());
using var accelerator = context.CreateCPUAccelerator(0);
```

> **Note:** Cuda and OpenCL are not available in Blazor WebAssembly - `AllAcceleratorsAsync()` skips them in the browser. Use the Wasm backend for off-main-thread CPU compute in Blazor.

## 64-bit Emulation

GPU hardware typically supports only 32-bit operations. Both GPU backends provide software emulation for 64-bit types.

**i64 emulation** (`long`/`ulong` via `vec2<u32>`) is always enabled — ILGPU's IR requires Int64 for `ArrayView.Length` and indices.

**f64 emulation** (`double`) is configurable via `F64EmulationMode`:

| | **Dekker** (Default) | **Ieee** | **Ozaki** | **Disabled** |
|---|---|---|---|---|
| **Representation** | `vec2<f32>` (high + low) | IEEE-754 bit pattern (WGSL `vec2<u32>`, GLSL struct) | `vec4<f32>` (quad-float) | Native `f32` |
| **Precision** | ~48–53 bits mantissa | binary64, every operation rounded like .NET (bit-identical) | ~96 bits between operations, rounded to double on stores | 32-bit only |
| **Memory** | 8 bytes | 8 bytes | 16 bytes | 4 bytes |
| **Performance** | ⚡ Fast | 🐢 Slowest (integer arithmetic) | 🐢 ~2× slower than Dekker | ⚡⚡ Fastest |
| **Best for** | General compute, fractals | Results that must match CPU / CUDA / .NET exactly (codecs, reproducible encoders) | Extra precision | Rendering, max perf |

Ieee covers + - * /, Sqrt, `%`, Math.IEEERemainder, Math.FusedMultiplyAdd (one rounding), Floor / Ceiling / Truncate /
Round, conversions, comparisons and Min / Max. Transcendentals (Sin, Exp, Log, Pow, ...) are evaluated in f32 in every
emulated mode.

### Configuration Examples

```csharp
using SpawnDev.ILGPU;

// Default: Dekker double-float emulation
var options = new WebGPUBackendOptions();

// Every operation bit-identical to .NET
var options = new WebGPUBackendOptions { F64Emulation = F64EmulationMode.Ieee };

// Or per kernel load, without changing the accelerator's mode (5.4.20+). The scope follows this call through its awaits
// but not into other loads running at the same time; the kernel cache keeps one compile per mode.
using (F64EmulationScope.Use(F64EmulationMode.Ieee))
    lpc = await accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<double>, ArrayView<double>>(LpcKernel);

// Disable f64 emulation (double promoted to float, max performance)
var options = new WebGPUBackendOptions { F64Emulation = F64EmulationMode.Disabled };
```

## Runtime Backend Switching

You can switch backends at runtime by disposing old resources and creating new ones:

```csharp
// Dispose old resources
kernel = null;
outputBuffer?.Dispose();
accelerator?.Dispose();
context?.Dispose();

// Create new backend
context = await Context.CreateAsync(builder => builder.WebGL());
var devices = context.GetWebGLDevices();
accelerator = devices[0].CreateAccelerator(context);

// Reload kernel on new accelerator
kernel = accelerator.LoadAutoGroupedStreamKernel<...>(MyKernel);
outputBuffer = accelerator.Allocate1D<float>(length);
```

> **Important:** Kernels, buffers, and other resources are tied to their accelerator. You must recreate everything when switching backends.

## Verbose Logging

Enable debug logging per-backend:

```csharp
using SpawnDev.ILGPU.WebGPU.Backend;
using SpawnDev.ILGPU.WebGL.Backend;
using SpawnDev.ILGPU.Wasm.Backend;

WebGPUBackend.VerboseLogging = true;   // WebGPU
WebGLBackend.VerboseLogging = true;    // WebGL
WasmBackend.VerboseLogging = true;     // Wasm
```

This outputs compiled shader source, buffer binding details, and dispatch information to the browser console.

## Compiled Shader Inspection

After loading a kernel the generated shader source is captured automatically:

```csharp
using SpawnDev.ILGPU.WebGPU.Backend;   // WebGPUBackend
using SpawnDev.ILGPU.WebGL;            // WebGLAccelerator

// Available immediately after LoadAutoGroupedStreamKernel / LoadStreamKernel
string? wgsl = WebGPUBackend.LastGeneratedWGSL;       // WebGPU backend
string? glsl = WebGLAccelerator.LastGeneratedGLSL;    // WebGL backend
```

Both properties are `static` and updated on every kernel load (not just on dispatch), so they always reflect the most recently compiled shader regardless of whether the kernel has been launched yet.
