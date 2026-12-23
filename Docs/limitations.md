# Limitations & Constraints

SpawnDev.ILGPU runs ILGPU across both Blazor WebAssembly and desktop environments. Each platform introduces specific constraints. This page documents all known limitations and their workarounds.

## Critical: No Blocking Calls

**The #1 rule of Blazor WASM:** Never block the main thread.

Blazor WebAssembly runs on a single thread. Blocking that thread prevents JavaScript promises from resolving, causing a permanent deadlock.

### ❌ Will Deadlock or Throw

```csharp
var result = task.Result;            // DEADLOCKS - blocks on async result
task.Wait();                         // DEADLOCKS
task.GetAwaiter().GetResult();       // DEADLOCKS
buffer.GetAsArray1D();               // THROWS NotSupportedException on WebGPU/WebGL/Wasm (sync readback)
accelerator.Synchronize();           // THROWS NotSupportedException on WebGPU/WebGL/Wasm (sync wait)
```

### ✅ Correct Async Pattern

```csharp
// Flush() SUBMITS batched work without waiting — valid on every backend (no-op on desktop,
// submits the command encoder / worker queue on browser). Use it in a long dispatch loop.
accelerator.Flush();

// SynchronizeAsync() SUBMITS and WAITS for completion — the browser-safe way to wait.
await accelerator.SynchronizeAsync();

// CopyToHostAsync() is the only way to read GPU data back to CPU (it drains, then reads).
var results = await buffer.CopyToHostAsync<float>();
```

> **Rule:** Always propagate `async/await` through your entire call stack. Never use `.Result`, `.Wait()`, or `.GetAwaiter().GetResult()` on the main thread.
>
> **Never call the synchronous `accelerator.Synchronize()` on a browser backend — it THROWS `NotSupportedException`** (the single Blazor thread cannot block-wait). Use `await SynchronizeAsync()` to wait, or `Flush()` to submit without waiting. (It blocks-until-done only on the desktop backends: CPU/CUDA/OpenCL.) See [async.md](async.md).

## `throw` Not Supported in Kernels

The WGSL and GLSL transpilers cannot translate the IL `throw` instruction. If any code in your kernel (or methods it calls) contains a `throw`, compilation will fail.

### Common Offenders

Many `System.Math` methods contain implicit argument validation with `throw`. All browser backends (WebGPU, WebGL, Wasm) include **throw-free redirects** that handle the most common cases automatically:

| Method | Contains `throw`? | Auto-redirected? | Notes |
|--------|-------------------|:----------------:|-------|
| `Math.Clamp(val, min, max)` | ✅ Yes | ✅ Yes | Remapped at the IL frontend to `IntrinsicMath.Clamp` (= `Max(Min(val, max), min)`) before inlining. Verified on all 6 backends. |
| `Math.Round(x)` | ✅ Yes | ✅ Yes | Redirected to throw-free wrapper |
| `Math.Truncate(x)` | ✅ Yes | ✅ Yes | Redirected to throw-free wrapper |
| `Math.Sign(x)` | ✅ Yes | ✅ Yes | Redirected to throw-free wrapper |
| `MathF.FusedMultiplyAdd` | ✅ Yes | ✅ Yes | Redirected to throw-free wrapper |
| `XMath.Rsqrt(x)` | ✅ Yes | ✅ Yes | Redirected to throw-free wrapper |
| `XMath.Rcp(x)` | ✅ Yes | ✅ Yes | Redirected to throw-free wrapper |
| `MathF.Sin(x)` | ❌ No | — | Safe to use directly |
| `MathF.Sqrt(x)` | ❌ No | — | Safe to use directly |
| `Math.Min(a, b)` | ❌ No | — | Safe to use directly |
| `Math.Max(a, b)` | ❌ No | — | Safe to use directly |

> **Auto-redirects**: Two layers handle problematic .NET methods. (1) `Math.Clamp` (and `Math.Min`/`Max`/`Abs`) are remapped at the IL frontend by `RemappedIntrinsics` to their throw-free `IntrinsicMath` equivalents **before** the body is inlined — this is the robust path and works on all 6 backends (a backend-only redirect fires too late, after the frontend already tries to lower the `throw`). (2) `RegisterMathIntrinsics()` in each browser backend redirects the remaining cases (`Math.Round`, `Math.Truncate`, `Math.Sign`, `MathF.FusedMultiplyAdd`, `XMath.Rsqrt`/`Rcp`) at codegen time. You can use `Math.Clamp`, `Math.Round`, `Math.Truncate`, and `Math.Sign` directly in kernels.

### General Rule

Avoid calling any helper method that might throw exceptions. If you're not sure, check the .NET source for the method — if it contains `throw new ArgumentException(...)` or similar, it won't work unless a redirect is registered for it.

## No Reference Types in Kernels

Kernels can only work with **value types** (structs, primitives). Reference types (`class`, `string`, arrays) are not supported.

| ❌ Not Allowed | ✅ Allowed |
|----------------|-----------|
| `string` | `int`, `float`, `double`, `long` |
| `class` instances | `struct` instances |
| `int[]` (managed array) | `ArrayView<int>` |
| `object` | Primitives and value-type structs |

## No `ref` / `out` on the Kernel Entry Point

The kernel's top-level signature must use only by-value parameters. Use `ArrayView<T>` for output:

```csharp
// ❌ Won't work — kernel entry point can't take ref/out
static void Bad(Index1D i, ref int result) { }

// ✅ Use a buffer
static void Good(Index1D i, ArrayView<int> result) { result[0] = 42; }
```

**Helper methods called from a kernel CAN use `ref` / `out` parameters** (4.9.2-rc.18+). See [`kernels.md` — Helper Methods and Inlining](kernels.md#helper-methods-and-inlining) for when to mark helpers `[MethodImpl(MethodImplOptions.NoInlining)]` to avoid the WGSL/GLSL shader compile cliff at large kernels.

## Addresses Chosen at Run Time (WebGPU, WebGL)

WGSL and GLSL have no pointer variables. An address that is chosen at run time works within ONE view or array; the index is chosen instead:

```csharp
ref var e = ref (left ? ref items[i] : ref items[j]);   // fine on every backend
```

If the address can lie in different buffers, or be that of a local variable, WebGPU and WebGL refuse the kernel with an
`UnsupportedKernelFeatureException`. Load or store in each branch instead. The same goes for views (`left ? a : b`): WebGPU chooses between
parts of one view, WebGL needs the index chosen by the kernel. CUDA, OpenCL, Wasm and the CPU backends run all of these.

## No Recursion

GPU hardware doesn't support call stacks. Recursive functions must be rewritten as iterative loops.

## Float Precision

### f32 (Default for GPU Backends)

WGSL and GLSL natively support 32-bit floats (`f32` / `float`). Using `float` and `MathF` in kernels gives native GPU precision and performance.

### f64 (Double Precision)

`double` is **not natively supported** on most GPU hardware. Both GPU backends provide software emulation, controlled by `F64EmulationMode`:

- **Dekker** (default): `vec2<f32>` — ~48–53 bits mantissa, fast
- **Ieee**: the IEEE-754 bit pattern in integer arithmetic — every operation bit-identical to .NET (+ - * / Sqrt % IEEERemainder FusedMultiplyAdd, rounding, conversions, compares), slowest
- **Ozaki**: `vec4<f32>` — ~96 bits between operations, rounded to double only on stores (so register-resident chains differ from .NET), ~2x slower than Dekker
- **Disabled**: `double` promoted to `float` — max performance, loses precision

Emulated doubles work well for many use cases (fractals, scientific compute) but have performance overhead. For rendering and visual applications, use `F64EmulationMode.Disabled`.

> **Deep zoom limitation:** f32 precision limits useful Mandelbrot zoom to ~10⁶× magnification. Emulated f64 extends this significantly.

### NaN / Infinity Detection

GPU shader compilers may optimize away `val != val` self-comparisons or flush NaN during arithmetic. The WebGPU backend uses **bit-level detection** via `bitcast<u32>()` for reliable `float.IsNaN()` and `float.IsInfinity()` support. In kernels, always use `float.IsNaN(val)` and `float.IsInfinity(val)` — do not rely on manual patterns like `val != val` or `val * 0.0f != 0.0f`.

### i64 (Long / ULong)

`long` and `ulong` are always emulated as `vec2<u32>`. This cannot be disabled — ILGPU's IR uses Int64 for `ArrayView.Length` and indices, so i64 emulation is required for correctness.

## IL Trimming & AOT

No longer a limitation, with one condition for AOT and one exclusion:

```xml
<PropertyGroup>
  <!-- Trimming: supported (the default for a Blazor Release publish). Nothing to configure. -->
  <PublishTrimmed>true</PublishTrimmed>

  <!-- AOT: supported, but KEEP THE IL. .NET strips IL after AOT by default, and ILGPU
       compiles kernels FROM IL at runtime. -->
  <RunAOTCompilation>true</RunAOTCompilation>
  <WasmStripILAfterAOT>false</WasmStripILAfterAOT>
</PropertyGroup>
```

- **IL trimming is supported and enforced.** ILGPU, ILGPU.Algorithms, SpawnDev.ILGPU and SpawnDev.ILGPU.ML are
  `IsTrimmable`, and every trim (IL2xxx) analyzer warning is a build error in those libraries, so a new reflection
  hole fails their build instead of a consumer's app. Members ILGPU resolves by name are rooted
  (`ILGPU/Util/TrimmingAnnotations.cs`, `SpawnDev.ILGPU/BrowserTrimRoots.cs`); a consuming app needs no trimming
  configuration of its own. The ILGPU and ILGPU.ML test suites run against TRIMMED publishes.
- **Blazor WebAssembly AOT is supported - with the IL kept.** `RunAOTCompilation=true` +
  `WasmStripILAfterAOT=false`. The old "AOT breaks ILGPU" rule was about the IL being STRIPPED, not about AOT:
  with the IL kept, the frontend reads kernels as usual, and Mono's AOT runtime keeps its interpreter fallback for
  ILGPU's dynamically generated launchers. Verified end to end in a production app (Anaglyphohol: WebGPU kernels +
  ILGPU.ML inference), where AOT halved the per-frame host cost (DAv3 at 168x98: 43.8 -> 21.7 ms). Costs: a much
  larger `dotnet.native.wasm` (~55 MB with ILGPU.ML) and a long AOT build (over an hour, single core, for ILGPU.ML;
  see the next point for a fast build).
- **Faster AOT builds while you iterate: `-p:WasmDedup=false`.** By default (`WasmDedup=true`) the AOT compiler
  gathers the generic instantiations of every assembly into ONE module (`aot-instances.dll`) and compiles it on
  one core. ILGPU and ILGPU.ML are generic-heavy, so that single step is nearly the whole build. With
  `WasmDedup=false` each assembly compiles its own instantiations, in parallel. Measured on Anaglyphohol (ILGPU +
  ILGPU.ML, `TrimMode=full`, clean build): **65-80 min -> 4.5-5.3 min**, no measurable runtime difference (DAv3
  frame 14.8-15.4 ms vs 15.3 ms), but `dotnet.native.wasm` is **+53% larger** (+18.7 MB, symbols stripped), because
  instantiations used by several assemblies are compiled once per assembly. Use it for the build-and-test loop
  when you need to test under AOT, then publish the shipped build with the default if download size matters:

  ```bash
  dotnet publish -c Release -p:WasmDedup=false   # iteration: minutes, bigger download
  dotnet publish -c Release                       # release: the default (WasmDedup=true), smaller, slow build
  ```
- **Kernels with many parameters under AOT: fixed after 5.3.6.** Up to 5.3.6, loading a stream kernel with 6 or
  more parameters (`LoadStreamKernel`, `LoadAutoGroupedStreamKernel`, `LoadImplicitlyGroupedStreamKernel`) could kill
  the .NET runtime under AOT (`[MONO] * Assertion at ... interp.c:3420`; every later call then does nothing). The
  launcher ILGPU generates at runtime is interpreted under AOT, and Mono can bind a delegate to an interpreted
  method with more than 8 parameters only through a wrapper built ahead of time for that exact signature. The
  browser backends now launch stream kernels without that delegate. The explicit-stream loaders (`LoadKernel`,
  `LoadAutoGroupedKernel`, `LoadImplicitlyGroupedKernel`) still return the launcher delegate itself; they work
  when your own compiled code calls that delegate, which also makes the AOT compiler build its wrapper. Prefer the
  stream loaders for kernels with 6+ parameters in AOT builds.
- **Desktop NativeAOT (`PublishAot`) is NOT supported**: ILGPU emits kernel launchers with Reflection.Emit, which
  NativeAOT cannot run. The AOT analyzer stays on in these libraries, so those sites remain visible (IL3050).

> Older docs told you to set `PublishTrimmed=false` and `RunAOTCompilation=false`. Both are outdated. If a published
> build of an older version throws `MissingMethodException` / "Not supported intrinsic type", upgrade; do not
> disable trimming.

## SharedArrayBuffer and SIMD Requirements (Wasm Backend)

The Wasm backend uses Web Workers for parallel dispatch. `SharedArrayBuffer` is required for zero-copy data sharing between workers.

### Cross-Origin Isolation

The page must be served with these HTTP headers:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

### Automatic Setup

The demo includes `coi-serviceworker.js` which auto-injects these headers via a service worker — no server configuration needed for development.

### SIMD

The browser must have WebAssembly SIMD (since 5.4.96). Every current browser does, and Blazor WebAssembly's default build does not start without it.

### Without them

Without `SharedArrayBuffer` or SIMD there is no Wasm device: `WasmILGPUDevice.IsSupported` is false, `UnsupportedReason` says why, and backend selection goes on to WebGPU, WebGL or the CPU accelerator.

## Backend Feature Availability

Not all ILGPU features work on all backends:

| Feature | WebGPU | WebGL | Wasm | Cuda | OpenCL | CPU (Desktop) |
|---------|--------|-------|------|------|--------|---------------|
| Basic kernels | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 1D/2D/3D index | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Scalar params | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Struct params | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| SharedMemory | ✅ | ❌ | ✅ | ✅ | ✅ | ✅ |
| Group.Barrier() | ✅ | ❌ | ✅ | ✅ | ✅ | ✅ |
| Dynamic SharedMemory | ✅ | ❌ | ✅ | ✅ | ✅ | ✅ |
| Group.Broadcast | ✅ | ❌ | ✅ | ✅ | ✅¹ | ✅ |
| Atomics | ✅ | ❌ | ✅ | ✅ | ✅ | ✅ |
| In-kernel scatter / multi-store per thread⁶ | ✅ | ❌ | ✅ | ✅ | ✅ | ✅ |
| Warp/Subgroup ops | ✅² | ❌ | ✅⁷ | ✅ | ✅¹ | ✅ |
| f64 emulation | ✅ | ✅ | N/A (native) | N/A (native) | N/A (native) | N/A (native) |
| i64 emulation | ✅ | ✅ | N/A (native) | N/A (native) | N/A (native) | N/A (native) |
| ILGPU Algorithms | ✅⁴ | ⚠️³ | ✅⁵ | ✅ | ✅ | ✅ |

¹ Requires device subgroup support. OpenCL shuffle needs `cl_intel_subgroups` (Intel) or `cl_khr_subgroup_shuffle` + `cl_khr_subgroup_shuffle_relative` (NVIDIA/AMD). Dynamically detected.  
² Requires the adapter's `subgroups` feature  
³ Host-level only: `CreateRadixSort` / `CreateRadixSortPairs` (all key types), `CreateScan` and `CreateReduction` / `Reduce` run as shared-memory-free multi-pass dispatches. In-kernel group/warp algorithms and Histogram need shared memory or atomics and throw `UnsupportedKernelFeatureException`  
⁴ WebGPU: RadixSort, Scan, Reduce, Histogram fully supported and tested  
⁵ Wasm: RadixSort, Scan, Reduce, Histogram fully supported with fiber-based phase dispatch and spin barriers across the worker pool  
⁷ Emulated: `WarpSize` 8, shuffles through a shared-memory exchange (no hardware warps); results match the CPU backend  
⁶ WebGL Transform-Feedback captures one output record per vertex at the thread's own slot (gather-only). A kernel writing a computed/arbitrary output index, or >1 element of one buffer per thread that isn't the consecutive `v*K+slot` layout, can't run in-kernel on WebGL. Declare `AcceleratorRequirements.RequiresScatterStores = true` to filter WebGL at selection time. (WebGL still scatters at the host/algorithm layer — e.g. RadixSort via render-to-texture.) A compile-time fail-loud guard for this is a tracked open item (`Plans/webgl-multistore-fail-loud-guard-plan-2026-06-13.md`).

## Browser Compatibility

| Browser | WebGPU | WebGL | Wasm |
|---------|--------|-------|------|
| Chrome / Edge 113+ (desktop) | ✅ | ✅ | ✅ |
| Chrome 121+ (Android) | ✅ | ✅ | ✅ |
| Firefox 141+ | ✅ Windows; macOS on Apple Silicon from 145; Linux / Android not yet | ✅ | ✅ |
| Safari 26+ (macOS, iOS, iPadOS) | ✅ | ✅ | ✅ |
| Older browsers | ❌ | ✅ | ✅ |

WebGPU support changes quickly; the [gpuweb implementation status](https://github.com/gpuweb/gpuweb/wiki/Implementation-Status) page is the current reference. `CreatePreferredAcceleratorAsync()` falls back to WebGL (then Wasm) wherever WebGPU is missing.

Firefox's `copyExternalImageToTexture` refuses video sources; `IExternalImageCopier` detects that and goes through a canvas (see [Canvas Rendering & Image Input](canvas-rendering.md#image-and-video-input-iexternalimagecopier)).

## Namespace Collision

SpawnDev.ILGPU uses the `SpawnDev.ILGPU` namespace, which can collide with the `ILGPU` namespace from the forked ILGPU library. When both are in scope, use the `global::` prefix:

```csharp
using SpawnDev.ILGPU;       // SpawnDev extensions
using global::ILGPU;         // Original ILGPU types
using global::ILGPU.Runtime; // Original ILGPU runtime
```

This is a known issue preserved for backward compatibility.

## WebGPU Binding Limit

WebGPU allows a limited number of storage buffers per shader stage (`maxStorageBuffersPerShaderStage`; the spec minimum is 8, and 10 is common). The WebGPU device is created with the adapter's maximum, and `accelerator.MaxStorageBufferBindings` reports it. Every `ArrayView` kernel parameter uses one storage buffer and the packed scalar parameters use one more, so a kernel can take at most `MaxStorageBufferBindings - 1` views (9 on a 10-binding adapter). Past the limit, dispatch throws `InvalidOperationException` naming the counts. Combine related arrays into one `ArrayView<MyStruct>` to stay under it.

## Maximum Parameter Count

ILGPU supports up to ~19 kernel parameters. If you approach this limit, pack related values into structs:

```csharp
// ❌ Too many parameters
static void Bad(Index1D i, ArrayView<float> d, float a, float b, float c, float d2, ...) { }

// ✅ Pack into a struct
public struct Config { public float A; public float B; public float C; public float D; }
static void Good(Index1D i, ArrayView<float> data, Config config) { }
```

## Troubleshooting

### "Unknown hard error" dialog on Windows

**Velocity** (the default SIMD CPU backend, [velocity.md](velocity.md)): groups are limited to 256 threads in total, `Vector256` / `Vector512` device types do not exist yet, and it is not available in the browser.

If you see an "Unknown hard error" dialog when running ILGPU kernels on the CPU backend, this is caused by the **Windows Error Reporting** service being disabled.

**Fix:** Enable the Windows Error Reporting service:
1. Open Services (Win+R, type `services.msc`)
2. Find "Windows Error Reporting Service"
3. Set startup type to "Manual" or "Automatic"
4. Start the service

This allows Windows to handle process crashes properly instead of showing the raw error dialog. The underlying issue is typically an assertion failure in the CPU backend from out-of-bounds array access — check your kernel index calculations and buffer sizes.
