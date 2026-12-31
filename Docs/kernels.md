# Writing Kernels

A kernel is a function that runs in parallel across many threads. SpawnDev.ILGPU compiles your C# kernel code into the target backend's native language — WGSL or GLSL for browser GPUs, PTX or OpenCL C for desktop GPUs, or WebAssembly / native threads for CPU backends.

## Kernel Basics

A kernel is typically a **static void** method. The first parameter is an **index type** that identifies which thread is running. Think of it as the body of a massively parallel `for` loop:

```csharp
// This kernel runs once per element — each thread gets a unique index
static void MyKernel(Index1D index, ArrayView<float> data, float multiplier)
{
    data[index] = data[index] * multiplier;
}
```

When you launch this kernel with 1000 elements, 1000 threads execute simultaneously, each with a different `index` value from 0 to 999.

### Lambda Kernels

You can also write kernels as C# lambdas that capture local variables. Captured scalar values (`int`, `float`, `long`, etc.) are automatically passed to the GPU at dispatch time:

```csharp
int multiplier = 5;
float offset = 0.5f;
var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>>(
    (index, buf) => { buf[index] = index * multiplier + offset; });
kernel((Index1D)length, buffer.View);
```

> **Note:** Only scalar value types can be captured. `ArrayView` captures are not supported — pass them as explicit kernel parameters instead.

### Higher-Order Kernels with DelegateSpecialization

`DelegateSpecialization<T>` lets you write one kernel that accepts different operations as parameters. The delegate is resolved at dispatch time and **inlined at compile time** — the GPU never sees a function pointer, never branches on op-tag, never pays a virtual-call cost:

```csharp
static int Negate(int x) => -x;
static int Square(int x) => x * x;

static void MapKernel(Index1D index, ArrayView<int> buf,
    DelegateSpecialization<Func<int, int>> transform)
{
    buf[index] = transform.Value(buf[index]);
}

var kernel = accelerator.LoadAutoGroupedStreamKernel<
    Index1D, ArrayView<int>, DelegateSpecialization<Func<int, int>>>(MapKernel);

// Same kernel, different operations
kernel(size, buffer, new DelegateSpecialization<Func<int, int>>(Negate));
kernel(size, buffer, new DelegateSpecialization<Func<int, int>>(Square));
```

Each unique target method produces a **cached specialized kernel compilation**. The first dispatch with `Negate` compiles a kernel that has `-x` baked in. The first dispatch with `Square` compiles a separate kernel that has `x * x` baked in. Subsequent dispatches with the same target method reuse the cached compilation.

#### When to use it

The pattern shines when you have **one data-shape, many ops**. Without `DelegateSpecialization` you'd write N near-identical kernels; with it you write one and pay a single compilation per op variant you actually call.

Real-world examples:
- **Element-wise tensor ops** — Add, Sub, Mul, Div, Min, Max all run over the same `(ArrayView<float> a, ArrayView<float> b, ArrayView<float> out)` shape.
- **Reductions** — sum, product, min, max, all, any all reduce over the same input view, only the combine function differs.
- **Activation functions** in ML — ReLU, GELU, Sigmoid, Tanh applied element-wise over the same buffer shape.
- **Sort / scan with custom comparators or combiners** — `ILGPU.Algorithms` uses this pattern internally.

If you find yourself writing four kernels named `AddKernel`, `SubKernel`, `MulKernel`, `DivKernel` that differ only by one operator, that's the moment to collapse them into a single `BinaryOpKernel<DelegateSpecialization<Func<float, float, float>>>` and four delegate values. Same final code on the GPU; one source-of-truth on the C# side.

#### Multi-argument signatures

Any `Func<...>` or `Action<...>` shape works as long as the parameter and return types are kernel-legal value types:

```csharp
static float Add(float a, float b) => a + b;
static float Mul(float a, float b) => a * b;

static void BinaryOpKernel(
    Index1D index,
    ArrayView<float> a, ArrayView<float> b, ArrayView<float> result,
    DelegateSpecialization<Func<float, float, float>> op)
{
    result[index] = op.Value(a[index], b[index]);
}

var kernel = accelerator.LoadAutoGroupedStreamKernel<
    Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>,
    DelegateSpecialization<Func<float, float, float>>>(BinaryOpKernel);

kernel(length, aView, bView, sumView, new DelegateSpecialization<Func<float, float, float>>(Add));
kernel(length, aView, bView, prdView, new DelegateSpecialization<Func<float, float, float>>(Mul));
```

#### Rules

- **Target method must be `static`.** Instance methods cannot be specialized.
- **No captured locals.** A lambda that captures variables (`(x) => x + capturedScalar`) won't work — `DelegateSpecialization` resolves the target method by reflection and bakes that method's body in. There's no closure to carry the captured value. If you need a captured scalar, pass it as an explicit kernel parameter alongside the delegate.
- **Target body follows kernel rules.** No `catch`, no `ref`/`out` on the delegate's signature itself, value types only. Helper methods called from the target body still follow `[MethodImpl(NoInlining)]` rules described above.
- **One delegate, as the last parameter.** The kernel may keep it in a local variable and pass it on to its own static helper methods (5.4.100+). Which delegate is called must be known at compile time: one chosen by a condition inside the kernel is refused with an error.

## Kernel Rules

These rules apply to all kernel code — they come from ILGPU's design and the constraints of GPU execution:

| Rule | Details |
|------|---------|
| Must be `static` (or a lambda) | Instance methods are not supported (except capturing lambdas) |
| Must return `void` | Kernels don't return values — use output buffers |
| First parameter is the index | `Index1D`, `Index2D`, or `Index3D` |
| Value types only | No classes, no `string`, no reference types. `System.Numerics` vectors and matrices are fine (5.4.98+) |
| No `catch` | Kernels cannot catch exceptions. A `throw` ends the method: [see below](#exceptions-in-kernels-5498). `try` with `finally`, `using` and `foreach` over an enumerator with `Dispose` work (5.4.100+) |
| No recursion | GPU hardware doesn't support call stacks |
| No heap allocation | No `new` of classes or strings inside kernels. Structs are fine, and so is a device-local array with a compile-time-constant length (`var acc = new float[16];`, `new float[3, 5]`), indexed by constants or runtime values, on all 6 backends (4.16.0+; several dimensions, `Length` and arrays created in a loop: 5.4.96+). It starts at zero every time it is created |

> **`ref` / `out` parameters are supported in helper methods** called from a kernel — see "Helper Methods and Inlining" below. They are NOT supported on the kernel's own top-level signature (the entry point itself).

## Helper Methods and Inlining

Kernels often call private static helper methods to share common logic. By default ILGPU **inlines every helper into the kernel at IR level** — the GPU never sees a function call, just a flat kernel body. For small helpers this is what you want: zero call overhead, all values stay in registers, the optimizer can see across the boundary.

For **large helpers called many times**, default inlining is a problem. Each call site duplicates the helper body. A 500-IL-instruction helper called 32 times becomes a 16,000-IL-instruction straight-line kernel body, and on shader backends that translates to a multi-thousand-line WGSL/GLSL `fn main()` that hits the browser's shader validator size cliff:

- Chrome's WGSL validator (Tint) rejects oversized shaders with `Invalid BindGroupLayout` after 15-30 seconds of validator work.
- ANGLE D3D11 fails to compile vertex shaders past a similar threshold.
- Compile time becomes the dominant cost of every kernel dispatch.

The fix: mark the helper with `[MethodImpl(MethodImplOptions.NoInlining)]`. ILGPU's IR Inliner respects the attribute; the helper stays as a separate Method in the IR; the codegen emits a real WGSL/GLSL `fn` definition + N call sites. Validator chews through it in milliseconds.

```csharp
using System.Runtime.CompilerServices;

public sealed class Vp9Idct16x16Kernel
{
    private static void IdctKernel(
        Index1D blockIdx,
        ArrayView<short> coeffs,
        ArrayView<byte> dest,
        int blockCount,
        int blockStrideBytes)
    {
        // ... 16 row-pass calls + 16 column-pass calls = 32 call sites
        Idct16Row(
            coeffs[rBase + 0], /* ... 15 more short inputs */,
            out int o0, /* ... 15 more out int outputs */);
        // ... rest of kernel body
    }

    // Without [NoInlining], this 500-IL helper inlines 32x = ~16,000 IL =
    // ~3,800-line WGSL straight-line block = Tint validator rejects with
    // "Invalid BindGroupLayout".
    //
    // With [NoInlining], WGSL emits one `fn Idct16Row_NN(...)` definition
    // + 32 function calls. Compile is sub-second.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void Idct16Row(
        short i0, short i1, /* ... 14 more short inputs */,
        out int o0, out int o1, /* ... 14 more out int outputs */)
    {
        // ... 7-stage butterfly arithmetic
    }
}
```

### When to use `[MethodImpl(NoInlining)]`

| Pattern | Use NoInlining? | Why |
|---------|-----------------|-----|
| Small helper (< ~100 IL), 1-2 call sites | **No** | Default inlining is faster; no compile cliff. |
| Small helper, called dozens of times in a loop | **No** | Inlining is still cheap and lets the compiler hoist invariants. |
| Large helper (> ~200 IL), ≥ 8 call sites | **Yes** | Inlining produces giant straight-line shader code. |
| Helper does butterfly arithmetic / DCT / FFT-style stages | **Likely yes** | These are typically dense and called many times; even if they fit at small scale, scale with kernel size. |
| Helper uses `Group.Barrier()`, `LocalMemory`, atomics | **No** | WGSL barrier-uniformity requires barriers to be at the same textual depth for all threads — only safe under inlining. |
| Helper takes `ArrayView<T>` view parameters | **Yes, for the same size reasons** | WebGPU emits such a helper once per *binding tuple* (5.4.x, view helpers as functions; 64-bit `long` / `ulong` / `double` views since 5.4.66) when each view argument is a kernel parameter or a sub-view of one, of a byte / short / 32-bit / 64-bit / Half / BFloat16 / FP8 element type, the helper uses no atomics, barriers, memory barriers, warp shuffles / broadcasts, grid / group / warp / lane indices or dimensions, or shared memory, and the kernel uses no atomics anywhere. Otherwise, and always on WebGL, the call is inlined at IR level (`InlineAddressParameterCalls`), `[NoInlining]` or not. The attribute applies as usual on Wasm, CUDA, OpenCL and CPU. |
| Helper takes a `LocalMemory` view | Depends | WebGPU passes a local array as `ptr<function, array<T, N>>` plus an offset; WebGL inlines it. |

### What the codegen does on each backend

| Backend | Without `[NoInlining]` | With `[NoInlining]` |
|---------|------------------------|--------------------|
| **WebGPU** | Inlined into kernel WGSL | Standalone `fn helper_NN(...)` definition + call sites |
| **WebGL** | Inlined into kernel GLSL | Standalone `void fn_helper_NN(...)` + `inout` ref params + call sites |
| **Wasm** | Inlined into kernel Wasm body | Wasm function + `call` instructions (multi-block helpers + barrier helpers also use this path) |
| **CUDA / OpenCL** | Native function calls (the upstream ILGPU PTX/CL backends) | Same — these backends already support native fn calls |
| **CPU** | Native .NET function calls | Same |

### Helper parameter shapes that work with `[NoInlining]`

The fn-definition codegen path (4.9.2-rc.18+) supports:

- `int`, `long`, `float`, `double`, `bool` and other scalar value types as input params
- `short` / `byte` / `Half` / `BFloat16` and other sub-word scalars (with sign-extending narrowing on cast)
- `ref T` / `out T` for primitive value types — lowers to `ptr<function, T>` in WGSL, `inout T` in GLSL
- Struct value types (lowered field-by-field)
- Multiple call sites (each gets its own scratch slot for ref/out params)

Kept inline even when marked `[NoInlining]` (correct, but no shader-size benefit there):

- On WebGL: any `ArrayView<T>` / `LocalMemory` view parameter.
- On WebGPU: a view argument that is not a kernel parameter or a sub-view of one (a view chosen at run time, loaded from
  memory, cast to another element type), a packed 4-bit or structure element type, a helper that uses atomics, barriers,
  memory barriers, warp shuffles / broadcasts, grid / group / warp / lane indices or dimensions, or shared memory, or any
  helper call in a kernel that uses atomics anywhere.

Not supported inside `[NoInlining]` helpers (use default inlining instead):

- `LocalMemory<T>` allocation inside the helper (pass a scratch view in instead)
- Barrier / shared-memory access from inside the helper

### Why the IR Inliner respects `[MethodImpl(NoInlining)]`

ILGPU's `Inliner` pass at `ILGPU/IR/Transformations/Inliner.cs` checks the `MethodImplementationFlags` of each method's source `MethodInfo`. When `NoInlining` is set, the Inliner returns early before tagging the method with `MethodFlags.Inline` — so the call survives as a `MethodCall` IR node instead of being expanded into the caller. The backend codegen then sees the call and emits a real function-definition + call-site pair (or the inline-at-codegen-time fallback on backends that don't yet support fn definitions for that helper shape).

### The default rules, exactly

Whether a call is inlined is decided per method (`Inliner.SetupInliningAttributes`) and then per kernel (`Inliner.InlineCalls`):

| Method | Inlined? |
|--------|----------|
| `[MethodImpl(NoInlining)]` | **Never.** Stays a call. |
| `[MethodImpl(AggressiveInlining)]`, or a method of ILGPU itself | **Always**, past both caps and the budget below. |
| Over 1,024 IL instructions | **Never** automatically. Stays a call (mark it `AggressiveInlining` to force it). |
| Up to 1,024 IL instructions, `InliningMode.Aggressive` (**the default**) | Yes, while the kernel's budget lasts. |
| Up to 32 IL instructions, `InliningMode.Conservative` | Yes (larger methods stay calls in this mode). |

**The per-kernel budget:** inlining stops adding methods of more than 32 IL instructions once the kernel has absorbed 2,048 IL
instructions from them; the remaining calls stay calls (methods of 32 or fewer instructions always inline and do not count).
So whether a mid-size helper ends up inlined can depend on how much else the kernel inlined first. For a helper you want shared
on every backend, say so with `[MethodImpl(NoInlining)]` rather than relying on its size or the budget.

Choose the mode on the context:

```csharp
using var context = Context.Create(builder => builder.AllAccelerators().Inlining(InliningMode.Conservative));
```

The numbers are `MaxNumILInstructionsAggressiveCap`, `MaxNumILInstructionsToInline` and `CumulativeInlinedILBudget` in
`ILGPU/IR/Transformations/Inliner.cs`.

### Diagnosing the compile cliff

If you see this on WebGPU:
```
[WebGPU] 4 GPU error(s) during dispatch:
[Invalid BindGroupLayout (unlabeled)] is invalid.
 - While calling [Device].CreateBindGroup([BindGroupDescriptor]).
[Invalid ComputePipeline (unlabeled)] is invalid.
```
…with each test taking 15-30 seconds before the failure surfaces, the kernel is hitting Tint's shader size limit. Find the largest helper called repeatedly from your kernel, mark it `[MethodImpl(MethodImplOptions.NoInlining)]`, and re-run. Compile should drop from 15-30 s to sub-second.

## Index Types

The index type determines the dimensionality of the kernel's execution grid:

### Index1D — Linear Processing

```csharp
static void Process1D(Index1D index, ArrayView<float> data, float value)
{
    data[index] = value;
}

// Launch: each element gets one thread
kernel((Index1D)data.Length, data.View, 42.0f);
```

### Index2D — Image/Matrix Processing

```csharp
static void Process2D(
    Index2D index,
    ArrayView2D<uint, Stride2D.DenseX> pixels,
    int width, int height)
{
    int x = index.X;
    int y = index.Y;
    if (x >= width || y >= height) return;

    // Process pixel at (x, y)
    uint r = (uint)(255 * x / width);
    uint g = (uint)(255 * y / height);
    pixels[index] = (0xFFu << 24) | (r << 16) | (g << 8) | 0xFF;
}

// Launch with 2D extent
kernel(buffer.IntExtent, buffer.View, width, height);
```

### Index3D — Volume/Voxel Processing

```csharp
static void Process3D(
    Index3D index,
    ArrayView<float> volume,
    int width, int height, int depth)
{
    int x = index.X, y = index.Y, z = index.Z;
    int i = x + y * width + z * width * height;
    volume[i] = x + y + z;
}
```

## Loading and Launching Kernels

### LoadAutoGroupedStreamKernel (Recommended)

The simplest way to load a kernel. ILGPU automatically determines the optimal workgroup size:

```csharp
// Load once (compile + cache)
var kernel = accelerator.LoadAutoGroupedStreamKernel<
    Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>>(VectorAddKernel);

// Launch (fire-and-forget — work is queued)
kernel((Index1D)length, bufA.View, bufB.View, bufC.View);

// Wait for completion
await accelerator.SynchronizeAsync();
```

### Kernel Delegate Caching

For render loops and repeated invocations, cache the kernel delegate:

```csharp
// Declare as a field
private Action<Index2D, ArrayView2D<uint, Stride2D.DenseX>, float, float>? _renderKernel;

// Load once
_renderKernel = accelerator.LoadAutoGroupedStreamKernel<
    Index2D, ArrayView2D<uint, Stride2D.DenseX>, float, float>(RenderKernel);

// Invoke repeatedly (no stream argument needed for auto-grouped)
_renderKernel(buffer.IntExtent, buffer.View, time, zoom);
```

A kernel lives as long as you hold what was loaded; the next garbage collection after that frees it. Since 5.4.97 the accelerator itself keeps a kernel that is loaded for the second time, so
code that loads it on every call does not compile it anew after each collection (`accelerator.MaxNumberOfKeptKernels`, `accelerator.ClearCache(...)` lets them go). A field is still the better
place: a load looks the kernel up in the cache and makes a new delegate.

> **Note:** The delegate type for `LoadAutoGroupedStreamKernel` does **not** include an `AcceleratorStream` parameter. The index type is the first argument when calling.

### Explicitly Grouped Kernels

For full control over workgroup size (required for shared memory and barriers):

```csharp
static void GroupedKernel(ArrayView<int> data, ArrayView<int> output)
{
    var globalIdx = Grid.GlobalIndex.X;
    var localIdx = Group.IdxX;
    var groupSize = Group.DimX;

    // Use shared memory
    var sharedMem = SharedMemory.Allocate<int>(64);
    sharedMem[localIdx] = data[globalIdx];

    Group.Barrier(); // Wait for all threads in group

    // Process with shared data...
    output[globalIdx] = sharedMem[(localIdx + 1) % groupSize];
}
```

## Parameter Types

### Scalar Parameters

Scalars (`int`, `uint`, `long`, `ulong`, `float`, `double`, `bool`, `Half`, ...) are passed by value. `bool` scalar parameters work on all 6 backends since 5.3.1. On WebGPU all scalar parameters of a dispatch are packed into one small buffer, so they do not count against the storage-buffer binding limit:

```csharp
static void ScalarKernel(Index1D index, ArrayView<float> data, float multiplier, int offset)
{
    data[index] = data[index] * multiplier + offset;
}
```

### Struct Parameters

Custom structs work if they are **value types with fixed size**:

```csharp
public struct SimParams
{
    public float DeltaTime;
    public float Gravity;
    public int MaxIterations;
}

static void PhysicsKernel(Index1D index, ArrayView<float> positions, SimParams p)
{
    positions[index] += p.Gravity * p.DeltaTime;
}
```

#### Record structs and tuples (5.4.98+)

A `record struct` and a tuple are structs like any other, and kernels compare them as the host does:

```csharp
public readonly record struct Cell(int X, int Y, CellKind Kind);

static void FindKernel(Index1D i, ArrayView<Cell> cells, ArrayView<int> found, Cell wanted)
{
    found[i] = cells[i] == wanted ? 1 : 0;
}
```

`==`, `!=`, `with`, `Equals` and `GetHashCode` of records work, `Equals` and `CompareTo` of tuples, and `EqualityComparer<T>.Default` and `Comparer<T>.Default` in generic code. As in .NET, `Equals` (and so `==` of a record) takes NaN for equal to NaN, `==` of two floats does not. The type of every field has to implement `IEquatable<T>`: a field with a plain struct is refused with its name; make that struct a record, too.

### Vectors, Quaternions and Matrices of `System.Numerics` (5.4.98+)

`Vector2`, `Vector3`, `Vector4`, `Quaternion`, `Plane`, `Matrix3x2` and `Matrix4x4` work in kernels as they do on the host, on all backends:

```csharp
static void MoveKernel(Index1D i, ArrayView<Vector3> positions, ArrayView<Vector3> velocities, Matrix4x4 world, float step)
{
    positions[i] += velocities[i] * step;
    if (positions[i].Length() > 8)
        positions[i] = Vector3.Normalize(positions[i]) * 8;
    positions[i] = Vector3.Transform(positions[i], world);
}
```

The code is the one you know: a matrix is applied from the right (`v * M`), and nothing has to be transposed. Included are the constructors, operators, properties, `Dot`, `Cross`, `Length`, `Distance`, `Normalize`, `Lerp`, `Reflect`, `Clamp`, `Min`, `Max`, the functions per component (`Abs`, `Sin`, `Exp`, ...), `Transform`, `Slerp`, `Invert`, `Transpose` and the usual ways to create a matrix or quaternion. Not included are the projection, billboard, shadow and viewport matrices and `Matrix4x4.Decompose`: create those on the host and pass them as a parameter.

Results differ from .NET in the last digits only, and `Min` and `Max` treat NaN as `MathF.Min` and `MathF.Max` do on the device. A `Vector3` takes 12 bytes in a buffer, as on the host.

### GpuMatrix4x4 — GPU-Friendly 4×4 Matrix

SpawnDev.ILGPU includes `GpuMatrix4x4`, a GPU-friendly 4×4 matrix struct that auto-transposes from .NET's row-major `System.Numerics.Matrix4x4` to GPU column-major order. Use it for 3D transformations inside kernels:

```csharp
using SpawnDev.ILGPU;
using System.Numerics;

// On the host: create from a .NET Matrix4x4 (auto-transposes to GPU column-major)
var viewMatrix = Matrix4x4.CreateLookAt(
    new Vector3(0, 0, 5),   // eye
    Vector3.Zero,            // target
    Vector3.UnitY);          // up
var gpuMatrix = GpuMatrix4x4.FromMatrix4x4(viewMatrix);

// Pass directly as a kernel parameter
kernel((Index1D)count, positionsView, outputView, gpuMatrix);
```

```csharp
// In the kernel: use static transform methods
static void TransformKernel(
    Index1D index,
    ArrayView<float> positions,
    ArrayView<float> output,
    GpuMatrix4x4 matrix)
{
    int i = index * 3;
    float x = positions[i], y = positions[i + 1], z = positions[i + 2];

    // Transform point (rotation + translation)
    GpuMatrix4x4.TransformPoint(matrix, x, y, z, out float rx, out float ry, out float rz);

    output[i] = rx;
    output[i + 1] = ry;
    output[i + 2] = rz;
}
```

| Method | Description |
|--------|-------------|
| `GpuMatrix4x4.FromMatrix4x4(Matrix4x4)` | Auto-transposes from .NET row-major to GPU column-major |
| `GpuMatrix4x4.Identity` | Returns the identity matrix |
| `GpuMatrix4x4.TransformPoint(m, x, y, z, out rx, ry, rz)` | Applies rotation + translation |
| `GpuMatrix4x4.TransformDirection(m, x, y, z, out rx, ry, rz)` | Applies rotation only (no translation) |

> **Or `System.Numerics.Matrix4x4`?** Before 5.4.98 its functions did not work in kernels. Now both do. .NET uses row-major layout with `v * M`; `GpuMatrix4x4` is for code written the way of shaders, column-major with `M * v`.

### ArrayView Parameters

`ArrayView<T>` is the primary way to access GPU memory from kernels:

```csharp
static void CopyKernel(Index1D index, ArrayView<float> source, ArrayView<float> dest)
{
    dest[index] = source[index];
}
```

Multi-dimensional views:

```csharp
static void MatrixKernel(
    Index2D index,
    ArrayView2D<float, Stride2D.DenseX> matrix,
    ArrayView<float> result)
{
    int x = index.X, y = index.Y;
    result[y * matrix.IntExtent.X + x] = matrix[index] * 2.0f;
}
```

## Math Functions

### Supported Functions

ILGPU maps standard .NET math to GPU-native operations:

| C# | GPU Mapping | Notes |
|----|-------------|-------|
| `MathF.Sin(x)` | `sin(x)` | ✅ All backends |
| `MathF.Cos(x)` | `cos(x)` | ✅ All backends |
| `MathF.Tan(x)` | `tan(x)` | ✅ All backends |
| `MathF.Sqrt(x)` | `sqrt(x)` | ✅ All backends |
| `MathF.Pow(x, y)` | `pow(x, y)` | ✅ All backends |
| `MathF.Log(x)` | `log(x)` | ✅ All backends |
| `MathF.Exp(x)` | `exp(x)` | ✅ All backends |
| `MathF.Abs(x)` | `abs(x)` | ✅ All backends |
| `MathF.Floor(x)` | `floor(x)` | ✅ All backends |
| `MathF.Ceiling(x)` | `ceil(x)` | ✅ All backends |
| `Math.Min(a, b)` | `min(a, b)` | ✅ All backends |
| `Math.Max(a, b)` | `max(a, b)` | ✅ All backends |
| `MathF.FusedMultiplyAdd` | exact `a * b + c`, rounded once | ✅ All backends, see [below](#functions-of-net-that-throw) |
| `MathF.Atan2(y, x)` | `atan2(y, x)` | ✅ All backends |
| `x % y` (`float` / `double`) | exact remainder | ✅ All backends. Bit-exact to .NET (IEEE fmod: the truncated remainder, no rounding) since 5.3.1; WebGPU, WebGL, Wasm and CUDA route it to `FloatRemainder.Rem`, a shift-subtract division on integer operations. (Emulated f64 on WebGPU/WebGL keeps its own `f64_rem`.) |

### Accuracy (5.4.75+)

By default `MathF` / `Math` functions give the host's results within a few ulp on every backend, including those
whose own instructions are approximations: CUDA without the toolkit's LibDevice, WebGPU and WebGL. Tests
`MathFunctions_All_Float_MatchHost` / `_Double_MatchHost` check 15 functions against the host on every lane.

| Backend | float, measured max ulp | Notes |
|---------|-------------------------|-------|
| CUDA, OpenCL, CPU, Velocity, Wasm | 1-3 | LibDevice when loaded, else `IntrinsicMath.Accurate` |
| WebGPU | 1-5 | accurate functions in WGSL, sin / cos with exact range reduction |
| WebGL | 1-5, but pow up to ~150 and exp up to 58 | a workaround for an NVIDIA D3D11 driver bug, see below |

Where the accurate versions cost too much, choose per call or per context:

- **`IntrinsicMath.Fast.Exp(float x)`**: the hardware exp (`exp2(x * log2 e)`), within `4 + 1.25 |x|` ulp on every
  backend (test `FastExp_WithinBound`). For values that are normalized away, such as softmax and attention scores; in
  SpawnDev.ILGPU.ML's attention it is 2.6-2.8x faster on WebGPU than the accurate `MathF.Exp`.
- **`IntrinsicMath.Fast.Div(float a, float b)`**: the hardware's division, within 4 ulp for `|b|` and `|a / b|` between 2^-100
  and 2^100 (test `FastDiv_WithinBound`). A plain `/` is correctly rounded, which takes some 30 operations on WebGPU and WebGL.
- **`MathMode.Fast`** (context builder): every math function uses the backend's own instructions (approximate on
  WebGPU, WebGL and driver-only CUDA). `MathCost_Report` prints ns per call for both modes on each lane.

WebGL does not use the shared C# implementations: NVIDIA's Direct3D 11 driver miscompiles shaders that hold them next
to the log helpers (https://github.com/LostBeard/webgl-d3d11-tf-miscompile, NVIDIA bug 7244104, crbug 596544067; a
softmax cross-entropy returned NaN). They are written as GLSL functions there, with .NET's special cases. exp is GLSL's own,
whose error grows with `|x|` (58 ulp at the end of the range on Direct3D), and pow, `exp2(y * log2(x))`, has the rounding of that
product in it. Through 5.4.100 asin / acos / atan / sinh / cosh / tanh were GLSL's own as well, which are poor on Direct3D
(asin(0) = 6.8e-5).

**OpenCL** uses the driver's own functions, whose error differs from device to device: `MathF.Pow` was up to 2.3 ulp off on an RTX 2060, where CUDA and
WebGPU, with ILGPU's own function, stay below 0.8 (5.4.99+). The OpenCL specification allows 16 ulp for `pow`
and 5 for `tanh`, where Intel's CPU driver was 4 ulp off on one processor (AMD EPYC 7763) and within 3 on others.

**`Min`, `Max` and `Clamp` with NaN.** On CUDA, OpenCL, WebGPU and WebGL they are the device's own instructions, and these leave a NaN out: `Math.Max(float.NaN, 1f)`
is 1 on CUDA and OpenCL, and either on WebGPU and WebGL. .NET, and with it the CPU backend, Velocity and Wasm, returns NaN. Which of `0f` and `-0f` is the larger one
is open on OpenCL, WebGPU and WebGL. Where a NaN has to come through, ask for it: `float.IsNaN(x) ? x : Math.Max(x, 1f)`.

**Shader compilers that regroup float math (5.4.77+).** WGSL lets a device's compiler reassociate and fuse float
operations (spec 15.7.5); Apple's Metal does, so do Mesa's drivers. The accurate functions are built from error-free
transforms (TwoSum, two-product, Cody-Waite range reduction) whose error terms such a compiler cancels: on an Apple M6
cos(100) was 24 ulp off, sinh(88.7) NaN, pow 13 ulp. When ILGPU's probe finds such a device (`WebGPUBackend.GuardF64ErrorTerms`,
the same probe as the emulated doubles'), every rounded value of those transforms goes through
`IntrinsicMath.Accurate.Keep(x)`, which returns x as computed: WGSL XORs it with a zero the compiler cannot see. Elsewhere
`Keep` is the identity and costs nothing. Kernels with their own error-free transforms (compensated sums, double-float
arithmetic) can call `IntrinsicMath.Accurate.Keep` on each rounded sum or product the same way. Plain arithmetic is not
guarded: on such a device `a * b + c` may be fused and `v * 2 * 2^127` regrouped, as WGSL allows
(`FloatContraction_*` / `FloatConstantChains_*` skip there).

### Long loops per thread on Apple GPUs (WebGL)

On an Apple GPU, WebGL (Chrome and Safari run it on Metal) can abort a draw whose threads each run a very long loop. It
takes milliseconds, so it is no time limit, and it happens with few threads or many. No error is reported; everything after
it in that WebGL context returns zeros. Since 5.4.79 the backend detects this and throws, naming the kernel.

Measured on an Apple M6 (2026-12-16):

| Loop per thread | Aborted |
|-----------------|---------|
| two sums of up to 16,384 texture reads each | 0 of 160 runs |
| two sums of 32,768 reads | 1 of 4 |
| two sums of 65,536 reads | 2 of 3 |
| 4,864 iterations with emulated 64-bit index math and a bf16 decode | 2 of 2 |

Keep a thread's loop to a few thousand simple iterations, fewer with a heavy body: split a reduction over a whole image or
tensor into chunks (one thread per chunk, each a partial sum) and combine the partial sums in a second dispatch. Total work
does not matter; a 1.6-million-thread convolution with short loops runs fine. To find the kernel that broke a context, set
`WebGLAccelerator.DebugDispatchCanary = true` before creating the accelerator.

### Functions of .NET That Throw

Some of .NET's functions check their arguments and throw, which a kernel cannot do. ILGPU replaces them when it reads the kernel, on all backends, so they work like any other:

| C# | In a kernel |
|----|----------|
| `Math.Clamp(val, min, max)` | `Min(Max(val, min), max)`; `min > max` is not reported |
| `Math.Round(x)` | Rounds half to even like .NET (`MathF.Round(2.5f)` = 2) |
| `Math.Truncate(x)` | Toward zero |
| `Math.Sign(x)` | -1, 0 or 1; NaN gives 0 (.NET throws) |
| `MathF.FusedMultiplyAdd` | Rounded once, bit-identical to .NET; `double` too where the device has it. In integer arithmetic on WebGPU, WebGL and Wasm: `MultiplyAddEstimate` is the fast one there |

See [Limitations](limitations.md) for `throw` in your own code.

## Shared Memory

Shared memory allows threads within a workgroup to share data. It's much faster than global memory but limited in size.

> **Availability:** Supported on WebGPU, Wasm, CUDA, OpenCL, CPU and Velocity backends. WebGL does not support shared memory.

### 16-byte accesses on WebGPU (`AsAligned16`)

A view of a 16-byte struct of four 32-bit values (for example `float4`) read through `AsAligned16()` becomes one 16-byte
`vec4` access in WGSL, and a shared `float` array viewed that way (`a.Cast<F4>().AsAligned16()`) is declared
`array<vec4<f32>>`. WGSL 8.5.1.3 lets a write to one component of a vector write the whole vector, so two invocations
writing different lanes of the same element race (Apple's Metal loses such writes):

- **Shared memory** is handled for you (5.4.76): a shared array the kernel stores single lanes into (a `float` store through
  the scalar view, or a field store into a 16-byte element) is declared as a scalar array, and its 16-byte accesses go lane
  by lane. The WGSL says so on the declaration: `// scalar-backed (WGSL 8.5.1.3 ...): a scalar store in M`. To keep the
  16-byte accesses, have each invocation write whole elements (`a4[i] = new F4 { X = .., Y = .., Z = .., W = .. }`).
- **Global buffers** cannot be declared two ways in one dispatch, so the rule is yours: when a kernel reads a buffer through
  `AsAligned16()`, no two invocations may write different fields of the same element of it. Write whole elements.

### Static Shared Memory

```csharp
static void SharedMemKernel(ArrayView<int> data, ArrayView<int> output)
{
    // Allocate shared memory (compile-time size)
    var shared = SharedMemory.Allocate<int>(64);

    var localIdx = Group.IdxX;
    var globalIdx = Grid.GlobalIndex.X;

    // Load data into shared memory
    shared[localIdx] = data[globalIdx];

    // Wait for all threads
    Group.Barrier();

    // Read from neighbor in shared memory
    output[globalIdx] = shared[(localIdx + 1) % Group.DimX];
}
```

### Dynamic Shared Memory

Dynamic shared memory is sized at launch time:

```csharp
static void DynamicSharedKernel(ArrayView<int> data)
{
    var shared = SharedMemory.GetDynamic<int>();
    // Size is determined by the launch configuration
}

// Launch with dynamic shared memory config
var config = SharedMemoryConfig.RequestDynamic<int>(groupSize);
kernel((gridDim, groupDim, config), data.View);
```

## Pointers and `stackalloc` (5.4.98+)

An `unsafe` kernel can use pointers as in C#, and `System.Runtime.CompilerServices.Unsafe` without them:

```csharp
static unsafe void PointerKernel(Index1D i, ArrayView<int> data, ArrayView<int> output)
{
    fixed (int* p = &data[0])
    {
        int sum = 0;
        for (int* q = p; q < p + 4; q++) sum += *q;     // moved in a loop
        byte second = ((byte*)(p + i))[1];              // a part of a number
        output[i] = sum + second;
    }
    int* a = stackalloc int[8];                         // the same as new int[8], with a constant length
}
```

`p + i`, `p[-1]`, `q - p`, pointers to structures and their fields, `Unsafe.Add`, `Subtract`, `AddByteOffset`, `SubtractByteOffset` and `ByteOffset` count as they do in .NET.

WebGPU and WebGL have no pointers. ILGPU turns each address into the index of the view (or array, or local variable) it goes back to, so there:

- a pointer chosen at run time can point into different views, arrays and variables (5.4.100+), or be `null` (5.4.99+). See [Views and Addresses Chosen at Run Time](limitations.md#views-and-addresses-chosen-at-run-time-webgpu-webgl);
- a part of a number can be read everywhere, but written in local variables only: in a buffer, another thread could write the rest of the same number at the same time;
- two addresses can be compared if they lie in one buffer or array, or if one of them lies in an array or variable of the kernel. Whether two views are the same buffer is not known there;
- a position within a structure in a buffer must be known when the kernel is compiled: a field is, `data[i].V[3]` is (a fixed buffer or an inline array), `data[i].V[k]` with a variable `k` is not. Copy the structure into a variable first (see below).

What is not possible is refused when the kernel is compiled (`UnsupportedKernelFeatureException`).

`null` works on all backends since 5.4.99, for pointers and for references (`Unsafe.NullRef`, `Unsafe.IsNullRef`), also as a field of a structure or an argument:

```csharp
int* best = null;
for (int* p = start; p < end; p++)
    if (best == null || *p < *best) best = p;
output[i] = best != null ? *best : -1;
```

A test for `null` reads a `bool` that ILGPU keeps beside such a pointer. Do not test it as a number (`(long)p == 0`): the first element of a buffer has the number 0 in a shader.

## Finding the Launch That Takes Too Long (5.4.100+)

Windows resets a graphics card that also drives the screen when it does not answer for two seconds: the program loses its accelerator, and the error appears at some later
call. A launch that takes 0.2 seconds on a large card can take more than two on a small one. Measure before that happens, with less data or on the faster card:

```csharp
using (var measurement = accelerator.MeasureLaunches())
{
    RunMyKernels();
    LaunchReport report = await measurement.TakeAsync();   // waits for the launches so far
    Console.WriteLine(report);                             // one line per kernel: launches, total, longest
    Console.WriteLine(report.Longest);                     // "MyKernel: 41.204 ms, 1048576 threads in 4096 groups"
}
```

The times come from the device. OpenCL needs a context with `Profiling()`, WebGPU a device with timestamp queries (Chrome rounds to 0.1 ms unless it runs with
`--enable-webgpu-developer-features`); WebGL cannot measure launches (`NotSupportedException`). If something else runs on the device at the same time, its work is in the times.

Launches that are replayed, from a Cuda graph (`CudaStream.BeginCapture`) or a WebGPU dispatch plan, are not in the report: run the kernels without the recording to see each of them.
While a Cuda graph is recorded launches are only counted (`LaunchReport.NotMeasured`), and `TakeAsync` has to wait until `EndCapture`.

What helps against a launch that is too long: launch over a part of the index space at a time (`SubView`, or an offset as an argument), or fewer iterations per launch.

## Spans and Tables of Constants (5.4.99+)

`Span<T>` and `ReadOnlySpan<T>` work in kernels on all backends, over arrays of the kernel, `stackalloc`, and constants:

```csharp
static ReadOnlySpan<int> Primes => [2, 3, 5, 7, 11, 13];

static void SpanKernel(Index1D i, ArrayView<int> output)
{
    ReadOnlySpan<byte> text = "table"u8;                // constants: an array of the thread, filled once
    Span<int> work = stackalloc int[8];
    work.Clear();
    Primes[1..4].CopyTo(work[2..]);
    work[..5].CopyTo(work[1..]);                        // places that overlap, as in .NET
    Span<byte> bytes = MemoryMarshal.AsBytes(work);     // the same memory as bytes
    bytes[12] += text[i % text.Length];
    output[i] = work[3] + work.IndexOf(5) + Primes[i % Primes.Length];
}
```

- Indices, ranges, `foreach`, `Slice`, `Length` and `fixed (T* p = span)`;
- `CopyTo`, `TryCopyTo`, `Fill`, `Clear`, `Reverse`, `IndexOf`, `LastIndexOf`, `Contains`, `Count`, `SequenceEqual`, `StartsWith`, `EndsWith`, `AsSpan`;
- `MemoryMarshal.Cast`, `AsBytes`, `CreateSpan`, `CreateReadOnlySpan`, `GetReference`.

Every thread has its own copy of a table. A large one that many threads read belongs into a buffer. As everywhere in kernels there is no check of indices, and `CopyTo` into a span that is too short copies nothing and
[ends the method](#exceptions-in-kernels-5498) instead of throwing.

## Arrays in Structures (5.4.99+)

Fixed buffers (`fixed int V[4]`) and inline arrays (`[InlineArray(4)]`) work on all backends: as variables, arguments, static readonly values and elements of a buffer, also inside other structures. C# makes inline arrays of collection expressions, so
these work, too:

```csharp
[InlineArray(4)] public struct Four { int element; }
public unsafe struct Block { public fixed int V[4]; public Four W; }

static unsafe void Kernel(Index1D i, ArrayView<Block> data, ArrayView<int> output)
{
    var block = data[i];                    // a copy: with an index that is not a constant, WebGPU and WebGL need one
    block.V[i % 4]++;
    foreach (ref int w in block.W[1..3]) w = 0;
    data[i] = block;
    Span<int> sums = [block.V[0], i, 7];    // an inline array of three
    output[i] = sums[i % 3] + data[i].W[2]; // a constant index needs no copy
}
```

An inline array cannot have views as its elements.

## Generic Code (5.4.98+)

A kernel or helper can ask for its type, as on the host. The compiler knows the answer and removes the branches for other types, whatever they contain:

```csharp
static float Load<T>(T value) where T : unmanaged
{
    if (typeof(T) == typeof(Half)) return (float)(Half)(object)value;
    if (value is int i) return i * (1f / 65536);
    return value is float f ? f : throw new NotSupportedException($"{typeof(T)}");
}
```

`typeof(T) == typeof(X)`, `value is X x`, `switch` over types, `(X)(object)value`, `typeof(T).IsEnum` / `IsValueType` / `IsPrimitive`, `flags.HasFlag(x)` and the type tests inside .NET's own generic code work, as in `T.CreateChecked(x)` of the generic
numbers. An object that is kept, passed to a method or stored is refused: kernels have no objects.

## Exceptions in Kernels (5.4.98+)

No exception leaves a kernel. **A method that throws ends there and returns the default value of its type**; its caller goes on:

```csharp
static int Checked(int v)
{
    if (v < 0) throw new ArgumentOutOfRangeException(nameof(v), $"{v} is negative");   // returns 0 in a kernel
    return v * 2;
}
```

So code shared with the host keeps its checks, and has to handle such a value where it can occur in a kernel. `ArgumentOutOfRangeException.ThrowIfNegative(v)` and the other `ThrowIf...` methods do nothing in a kernel. The CPU backend (`AcceleratorType.CPU`)
is the exception: it runs a kernel as .NET code, and the exception arrives where you launch it or wait for it, which helps while debugging. While you look for a fault, create the context
with `Context.Builder.Assertions()`: a `throw` is then a failed assertion with the name of the exception and the method, on the backends that have assertions.

**`try` with `finally` works (5.4.100+)**, and so do `using` with a struct and `foreach` over a struct enumerator that has `Dispose`, which C# compiles to it. The `finally` block runs on every way out of the `try` block: at its end,
and at a `return`, `break`, `continue` or `goto` inside. Each of these ways gets a copy of the block, so keep it short when there are many. A `throw` is not such a way: it ends the method at once. A kernel with a `catch` block is refused with a
`NotSupportedException`, because the block would never run.

```csharp
foreach (var cell in new NeighbourCells(position))   // struct enumerator with Dispose
{
    using var scope = new CounterScope(ref visited);   // Dispose runs at continue, break and return, too
    if (cell.IsEmpty) continue;
    sum += cell.Weight;
}
```

## Checks That Run on the Host and in Kernels

`Trace.Assert` in code shared by both ends the whole process when it fails on the host, in release builds, too: .NET does that. `HostCheck.Assert(condition, message)` (5.4.98+) throws an exception there instead; in a kernel it is the same debug assertion, checked with `Context.Builder.Assertions()`.

## Control Flow

Standard C# control flow works in kernels:

```csharp
static void ControlFlowKernel(Index1D index, ArrayView<float> data, float threshold)
{
    float val = data[index];

    // If/else
    if (val > threshold)
        data[index] = threshold;
    else
        data[index] = val * 2.0f;

    // Loops
    float sum = 0;
    for (int i = 0; i < 10; i++)
        sum += val * i;

    data[index] = sum;
}
```

> **Performance tip:** Avoid divergent branches within a workgroup. When threads in the same workgroup take different paths, performance degrades because the GPU executes both paths sequentially.

## Common Patterns

### Stencil (Neighbor Access)

```csharp
static void Stencil1D(Index1D index, ArrayView<float> input, ArrayView<float> output)
{
    int i = index;
    int len = (int)input.Length;

    float left  = i > 0 ? input[i - 1] : 0;
    float center = input[i];
    float right = i < len - 1 ? input[i + 1] : 0;

    output[i] = (left + center + right) / 3.0f;
}
```

### Bounds Checking

Always guard against out-of-bounds access when the dispatch size may exceed the data size:

```csharp
static void SafeKernel(Index1D index, ArrayView<float> data, int actualLength)
{
    if (index >= actualLength) return;
    data[index] = data[index] * 2.0f;
}
```

### Packed Parameters

When you need many parameters, pack them into a struct or encode multiple values into fewer parameters:

```csharp
// Pack width and height into a single int
int packedSize = width * 65536 + height;

// In kernel:
int width = packedSize / 65536;
int height = packedSize - width * 65536;
```
