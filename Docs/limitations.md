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

## Exceptions in Kernels

A `throw` does not refuse a kernel any more (5.4.98+), but no exception leaves one: **the method with the `throw` ends there, and returns the default value of its type.** What it did before the `throw` has
happened. See [Writing Kernels](kernels.md#exceptions-in-kernels-5498). `catch` is not supported. `try` with `finally` works from
5.4.100 on, and so do `using` and `foreach` over a struct enumerator with `Dispose`, which C# compiles to it.

The checks inside the functions of .NET follow the same rule: a function that throws for a wrong argument returns zero for it. The functions of `Math`, `MathF` and `XMath` are not affected: they are replaced by ILGPU's own versions on
every backend, and `Math.Clamp(x, 5, 1)` is `Max(Min(x, 1), 5)`. Older versions refuse a kernel with a `throw`, also in a function it calls.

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

## Views and Addresses Chosen at Run Time (WebGPU, WebGL)

WGSL and GLSL have no pointer variables. ILGPU chooses numbers instead, so these work on every backend:

```csharp
ref var e = ref (left ? ref items[i] : ref items[j]);   // one view: the index is chosen
var from = even ? a : b;                                // two buffers (5.4.100+): which one, and where it starts
for (int pass = 0; pass < passes; pass++)
{
    // ...
    (from, to) = (to, from);                            // in a loop, too
}
```

Between different buffers, shared arrays, arrays and variables of the kernel, each use of `from` is a branch: `if (it is a) x = a[..]; else x = b[..];`.
Accesses that follow each other share it. It costs about what such a branch costs in your own code, and the shader contains the access once for each memory
it can be, so choose between few. For parts of ONE view there is no branch on WebGPU.

Refused with an `UnsupportedKernelFeatureException`: a chosen view that is stored in an array, that goes to a method which is not inlined, or that is cast to
another element type; a chosen address of a field that is chosen from again. WebGL has the limits it has for every view: one stored element per thread, no atomics.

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

In the Dekker and Ozaki modes a `double` is a sum of two or four `float` numbers, so it has their **range**: results above 3.4e38 are infinite. Products and quotients keep all their digits
as long as every number involved is above about 1e-22: below that the lower parts fall below 1.2e-38, which many GPUs (Apple's among them) treat as zero. A product with a factor below 1e-31
can be down to three digits there. Scale very small quantities, or use the Ieee mode or a backend with native `double`: both have the whole range.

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
- **A page that dies under AOT with `Assertion at ... loader.c:1826`** (.NET 10.0.16 and 11.0.1): a fault of Mono that a certain form of generic call brings out. When a generic method calls another one with one of its own type
  parameters and one fixed type, Mono's AOT compiler makes an instance for `object` as well, even where the constraint says `unmanaged` or `struct`. If that instance uses a delegate over a type that cannot exist with
  `object`, such as `Action<Index1D, ArrayView1D<T, Stride1D.Dense>>`, any later search for a compiled method can end the runtime. Which kernel is hit changes with each build. Put the open type parameter on a class:

  ```csharp
  static void Run<T>() where T : unmanaged
  {
      Kernels.Launch<T, FixedKeys>();      // can end the page: T is open, FixedKeys is fixed
      KernelsOf<T>.Launch<FixedKeys>();    // safe: T belongs to the class
  }
  ```

  Calls whose type arguments are all open or all fixed are safe. `Scripts/PartlyOpenCalls` lists the dangerous calls of a compiled library; it looks at a method's own code, not at what it calls. `Reduce` of `Half` had
  three such calls up to 5.4.101. When the call is in a library you cannot change, `LoadBoxedLaunchAutoGroupedKernel` and `LaunchBoxed` launch a kernel without the delegate:

  ```csharp
  Action<Index1D, ArrayView<float>, int> code = MyKernel;
  var kernel = accelerator.LoadBoxedLaunchAutoGroupedKernel(code.Method, out _);   // null on the desktop backends: use the normal loader there
  kernel?.LaunchBoxed(accelerator.DefaultStream, new Index1D(count), new object[] { buffer.View.AsContiguous(), 3 });
  ```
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
| In-kernel scatter / multi-store per thread⁶ | ✅ | ✅⁶ | ✅ | ✅ | ✅ | ✅ |
| Warp/Subgroup ops | ✅² | ❌ | ✅⁷ | ✅ | ✅¹ | ✅ |
| f64 emulation | ✅ | ✅ | N/A (native) | N/A (native) | N/A (native) | N/A (native) |
| i64 emulation | ✅ | ✅ | N/A (native) | N/A (native) | N/A (native) | N/A (native) |
| ILGPU Algorithms | ✅⁴ | ⚠️³ | ✅⁵ | ✅ | ✅ | ✅ |

¹ Requires device subgroup support. OpenCL shuffle needs `cl_intel_subgroups` (Intel) or `cl_khr_subgroup_shuffle` + `cl_khr_subgroup_shuffle_relative` (others; AMD's driver has sub-groups without them). Dynamically detected. An OpenCL device without sub-groups (NVIDIA's driver) has warps of one thread: `Warp.WarpSize` is 1, and a shuffle gives the thread its own value.  
² Requires the adapter's `subgroups` feature  
³ Host-level only: `CreateRadixSort` / `CreateRadixSortPairs` (all key types), `CreateScan` and `CreateReduction` / `Reduce` run as shared-memory-free multi-pass dispatches. In-kernel group/warp algorithms and Histogram need shared memory or atomics and throw `UnsupportedKernelFeatureException`  
⁴ WebGPU: RadixSort, Scan, Reduce, Histogram fully supported and tested  
⁵ Wasm: RadixSort, Scan, Reduce, Histogram fully supported with fiber-based phase dispatch and spin barriers across the worker pool  
⁷ Emulated: `WarpSize` 8, shuffles through a shared-memory exchange (no hardware warps); results match the CPU backend  
⁶ WebGL: stores at computed indices, several stores per thread and conditional stores go to their address *(since 5.4.7)*. One shape does not work: ONE store that writes several elements in one thread (a store in a loop over elements). The dispatch fails then, with an error that names the output; a kernel with more stores than the device's transform feedback can take is refused when it is loaded. Declare `AcceleratorRequirements.RequiresScatterStores = true` to filter WebGL at selection time. (At the host level WebGL scatters freely, e.g. RadixSort via render-to-texture.)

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
