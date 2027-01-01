# Precompiled Shaders (Offline Codegen, Build-Time Precompile, Runtime Cache)

SpawnDev.ILGPU transpiles .NET IL into GPU shader languages (WGSL, GLSL) and WebAssembly at runtime. Precompiled shaders let you move that transpilation off the runtime hot path and generate/inspect shader code on any machine without the target device. It is the classic AOT shader / pipeline-cache pattern (Unity shader variants, Vulkan `VkPipelineCache`, D3D precompiled bytecode) adapted to this fork's runtime transpiler.

The system has three layers, each independently useful:

| Layer | What | Status |
|-------|------|--------|
| **1 - Offline codegen** | Generate a kernel's WGSL/GLSL/Wasm for a capability profile with NO device, on any host OS. Powers cross-backend debugging. | **Shipped** |
| **3 - Runtime cache** | At kernel-load time, use a ready artifact for the active device profile instead of transpiling; fall back to runtime generation on a miss. A hit skips ILGPU's IR construction too (5.3.2+). | **Shipped (WebGPU)** |
| **2 - Build-time precompile** | A `.targets` (gated by `<SpawnDevPrecompileShaders>`) spawns a worker that reflects the built assembly, runs Layer 1 per `[PrecompiledKernel]` (kernel x profile), and writes `wwwroot/_shaders/{manifest.json + sidecars}` the runtime loader consumes. | **Shipped** - the precompiler worker is bundled in the package `tools/` folder (see [Layer 2 - Packaging](#packaging-shipping-the-build-tool)). |
| **Session export / import** | Save the shaders one session compiled (`ShaderArtifactSerializer.ExportCache()`) and register them in the next (`ImportCache(json)`), for apps that compile the same kernels every start. | **Shipped (WebGPU, 5.3.2+)** - see [Persisting a session's shaders](#persisting-a-sessions-shaders) |
| **`PersistentShaderCache`** | The session export / import done for you in the browser: one switch, stored in OPFS, imported when the WebGPU accelerator is created, rewritten in the background when the page generates new shaders. One store for every library on the page. | **Shipped (browser WebGPU, 5.4.68+)** - see [Automatic: PersistentShaderCache](#automatic-persistentshadercache) |

> The whole pipeline is verified end-to-end with no device/browser: `dotnet run --project SpawnDev.ILGPU.DemoConsole -- precompile-e2e` (build-time precompile -> emit -> runtime load -> cache hit), and a real `dotnet build` of a consumer with `<SpawnDevPrecompileShaders>true</...>` emits the artifacts via the `.targets`.

> Precompilation is a pure optimization. It is opt-in, profile-matched, and falls back to runtime generation on any miss, so it can never change results (global Rule 1).

---

## Quick start

### Inspect a kernel's generated code on any machine (Layer 1)

```csharp
using SpawnDev.ILGPU;

// No accelerator, no device - runs on a CI box with no GPU.
GeneratedKernel gen = ShaderCompiler.Generate(
    (Index1D i, ArrayView<float> data) => data[i] = i,
    CapabilityProfiles.WebGPUFull);   // a named profile

Console.WriteLine(gen.Source);        // the WGSL text (or gen.Binary for Wasm)
Console.WriteLine(gen.Metadata.GroupSize);
foreach (var d in gen.Diagnostics)    // pre-validation results, if any
    Console.WriteLine($"{d.Severity}: {d.Message}");
```

Or dump from the command line:

```bash
dotnet run --project SpawnDev.ILGPU.DemoConsole -- shader-gen
```

This replaces the older ad-hoc `WGSLDumpPath` / `wasm-dump` side channels with one uniform "generate any kernel for any backend/profile" path. It is JS-free and deterministic: `(IL, profile)` always produces identical bytes.

### Declare a kernel for build-time precompilation (Layer 2)

```csharp
[PrecompiledKernel(AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
[PrecompiledKernel(AcceleratorType.Wasm,   "Wasm-NativeF64-Subgroups")]
static void MyKernel(Index1D i, ArrayView<float> data) { /* ... */ }
```

```xml
<!-- in your .csproj -->
<PropertyGroup>
  <SpawnDevPrecompileShaders>true</SpawnDevPrecompileShaders>
</PropertyGroup>
```

When the flag is on, the build emits the precompiled artifacts (see [Layer 2](#layer-2---build-time-precompilation)); at startup the runtime registers them so the first load of `MyKernel` is a cache hit instead of a transpile. When the flag is off, behavior is exactly today's (runtime transpile) - precompilation is never a hidden default.

---

## Capability profiles

A `CapabilityProfile` is a serializable description of the codegen-relevant capabilities of a target device - only the things the transpilers actually branch on (native vs emulated f16/f64/i64, subgroups, max threads per group, storage-buffer binding limit, warp size). It is the single source of capability truth: the code generators read **only** from the profile, both offline and at runtime, so an offline artifact is byte-identical to what the live backend emits for a matching device.

### Built-in presets

> **f16 (and f64, i64) work on every backend.** Where the hardware lacks them, SpawnDev.ILGPU emulates them losslessly (f16 via `_f16_to_f32` / `_f32_to_f16` bit conversion, f64 via Dekker/Ozaki, i64 via paired u32). A profile's `Float16Native` / `Float64Native` / `Int64Native` flags do **not** gate whether the type is *supported* - they only select which **codegen path** the transpiler emits (native `f16` type vs emulation helpers + packed storage), because that changes the emitted shader and therefore the artifact. The `f16` in a preset NAME refers to native `shader-f16`; an artifact without it still runs f16 kernels, just via the emulated path.

WebGPU presets are keyed by **capability**, not by browser (WGSL is a W3C standard; what differs between browsers is the feature/limit set):

| Preset (`CapabilityProfiles.*`) | Name string | f64 | f16 codegen | subgroups | Notes |
|---|---|---|---|---|---|
| `WebGPUFull` | `WebGPU-Dekker-Subgroups-NativeF16` | Dekker (emul.) | native `shader-f16` | yes | modern Chrome-class; 10 bindings |
| `WebGPUNoSubgroups` | `WebGPU-Dekker-NativeF16` | Dekker (emul.) | native `shader-f16` | no (shared-mem fallback) | typical Firefox-class today |
| `WebGPUSubgroups` | `WebGPU-Dekker-Subgroups` | Dekker (emul.) | emulated f16 | yes | Apple Macs (5.4.80); 10 bindings |
| `WebGPUBaseline` | `WebGPU-Dekker` | Dekker (emul.) | emulated f16 | no | broadest device match (all paths emulated) |
| `WebGL2Baseline` | `WebGL2-Dekker` | Dekker (emul.) | emulated f16 | no | i64 also emulated; no shared memory/atomics/barriers |
| `WasmDefault` | `Wasm-NativeF64-Subgroups` | native | emulated f16 | yes (8-wide emulated warps) | native f64 + i64; 256 threads/group |

Profile names are ordered by codegen impact: **f64 strategy** (highest - changes the shader *and* the result; `Dekker`/`Ozaki`/`noF64` when emulated, `NativeF64` when native), then **`Subgroups`**, then **`NativeF16`**. The absence of `NativeF16` means *emulated* f16, not "no f16" - every profile runs f16 kernels. The name is a human label only; the cache key hashes the full field set, so it never needs to encode every field (i64-native and numeric limits are intentionally not in the name). There is room to add `Ozaki`/`noF64` f64 variants when first needed.

Every profile above supports f16 kernels; the column says which f16 codegen path the artifact uses. The profile string on `[PrecompiledKernel]` (its second constructor argument: `[PrecompiledKernel(AcceleratorType.WebGPU, "name")]`) (and the `.csproj` profile list) resolves against these names via `CapabilityProfiles.Resolve(name)`.

### Custom and device-snapshot profiles

```csharp
// Register a project-defined profile (resolvable by its Name).
CapabilityProfiles.Register(myProfile);

// Snapshot a LIVE device's effective capabilities - the only sanctioned place to read
// caps off a real device. Run this ON the target hardware to capture an exact profile
// for build-time precompile of that hardware.
CapabilityProfile p = CapabilityProfiles.FromAccelerator(accelerator);
```

---

## Layer 1 - Offline codegen

`ShaderCompiler.Generate(Delegate kernel, CapabilityProfile profile, KernelSpecialization? spec = null)` is the canonical, device-independent entry point. It drives the SAME `WGSLCodeGenerator` / `WasmKernelFunctionGenerator` / GLSL generator used at runtime, fed by the profile instead of a live adapter, and stops short of resource/pipeline creation. The result:

```csharp
public sealed record GeneratedKernel
{
    AcceleratorType Backend;            // WebGPU | WebGL | Wasm
    CapabilityProfile Profile;          // what it was generated for
    string? Source;                     // WGSL/GLSL text (text backends)
    byte[]? Binary;                     // Wasm bytes (binary backend)
    GeneratedKernelMetadata Metadata;   // group size, bindings, shared mem, barriers, emulation flags
    object? CodegenMetadata;            // backend-specific dispatch metadata (see Layer 3)
    IReadOnlyList<GeneratedKernelDiagnostic> Diagnostics; // pre-validation results
    bool HasErrors;
}
```

Guarantees (enforced by guard tests): generation is **deterministic** (no `GetHashCode`-derived naming, no timestamps in the artifact), **JS-runtime-free** (runs on CI with no `BlazorJSRuntime`), and **byte-identical** to what the live backend emits for a matching profile.

Use it for: debugging generated code on a machine without that backend, diffing codegen changes, and (with a pre-validator wired in) reporting a shader-validation error - e.g. a WGSL `cannot assign 'f32' to 'i32'` - with no device or browser.

---

## Layer 3 - Runtime cache

At kernel-load time the accelerator computes a cache key of `(stable kernel identity, active device profile)` and looks it up in `ShaderArtifactCache`:

- **Hit:** rebuild the compiled kernel from the cached shader + its `CodegenMetadata` (the dispatch info - scalar packing, binding count, i64-spinlock indices, coalesce manifest, dynamic-shared overrides - that is NOT recoverable from the shader text), skipping the transpiler.
- **Miss:** run the normal codegen and warm-register the result, so later loads in the same session hit even without build-time precompilation.

**Early hits (5.3.2+).** `WebGPUBackend` checks the cache BEFORE ILGPU builds the kernel's IR, so a hit skips IR construction, the IR transformations and the WGSL generation (an earlier hook ran after the IR and skipped only the WGSL). It needs the entry point's shared-memory specification, which the metadata records (`SharedMemoryStaticSize` / `SharedMemoryHasDynamic`); an older artifact without it falls back to a late hit. MEASURED (Anaglyphohol cold start, Blazor AOT): compiling 119 depth-model kernels took ~770 ms, ~400 ms of it IR work that ran even on a hit.

```csharp
ShaderArtifactCache.Hits;          // counters
ShaderArtifactCache.Misses;
ShaderArtifactCache.IrSkippedHits; // early hits (also counted in Hits)
ShaderArtifactCache.Count;         // registered artifacts
ShaderArtifactCache.Enabled = false;  // kill switch: force pure runtime generation (A/B, debugging)
```

Kernel identity is the method's full signature (declaring type + name + parameter types) - stable across builds, identical between the build-time task and the runtime, and never `Object.GetHashCode()` (a non-unique heuristic - see the kernelId-collision lesson in `Wasm/CLAUDE.md`). `DelegateSpecialization` kernels are emitted into a dynamic assembly named by a stable hash of the kernel's and its targets' signatures (5.3.2+), so they have a stable identity too. Other runtime-emitted kernels (a new dynamic assembly each session) never hit across sessions.

> Currently implemented for the **WebGPU** backend. The Wasm artifact is self-contained bytes (dispatch-parameter-independent); a Wasm load-hook is a follow-up.

---

## Layer 2 - Build-time precompilation

> **Status: mechanism complete + build-cycle verified.** The `[PrecompiledKernel]` attribute, the `ShaderPrecompiler` worker, the spawnable `SpawnDev.ILGPU.Precompiler` tool, the `SpawnDev.ILGPU.targets` automation, and the runtime loader all work and are verified end-to-end (a real `dotnet build` of a consumer emits artifacts; the runtime loads them). The remaining piece is shipping the worker tool inside the NuGet package - see [Packaging](#packaging-shipping-the-build-tool).

### Declaration

Method attributes say **what** to precompile:

```csharp
[PrecompiledKernel(AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
[PrecompiledKernel(AcceleratorType.Wasm,   "Wasm-NativeF64-Subgroups")]
static void MyKernel(Index1D i, ArrayView<float> data) { /* ... */ }
```

`.csproj` flags say **whether** and the global set:

```xml
<PropertyGroup>
  <SpawnDevPrecompileShaders>true</SpawnDevPrecompileShaders>            <!-- master toggle -->
  <SpawnDevPrecompileProfiles>WebGPU-Dekker-Subgroups-NativeF16;Wasm-NativeF64-Subgroups</SpawnDevPrecompileProfiles> <!-- optional global set -->
  <SpawnDevPrecompilePackaging>Content</SpawnDevPrecompilePackaging>     <!-- Content (default) | Embedded | Both -->
</PropertyGroup>
```

### What the build emits

By default (`Content` packaging), blobs are written as `wwwroot` content files so they are lazily fetched on demand, independently cacheable (browser cache + service worker + OPFS), and trivially inspectable:

```
wwwroot/_shaders/
  manifest.json                                  # kernel-key -> [{backend, profile, artifact path, content hash, codegen version}]
  {profile}/{kernelName}.{shorthash}.wgsl        # WebGPU shader text
  {profile}/{kernelName}.{shorthash}.meta.json   # CodegenMetadata sidecar (dispatch info)
  {profile}/{kernelName}.{shorthash}.wasm        # Wasm module bytes
```

The content hash in the filename gives immutable browser caching. Only the tiny `manifest.json` is consulted at startup; the heavy blobs are fetched on demand. `Embedded` packaging puts them in the assembly itself (below, the choice for a library); `Both` does both.

### Libraries: `Embedded` packaging (5.4.72)

A library that ships kernels (SpawnDev.ILGPU.ML, Codecs) sets:

```xml
<PropertyGroup>
  <SpawnDevPrecompileShaders>true</SpawnDevPrecompileShaders>
  <SpawnDevPrecompilePackaging>Embedded</SpawnDevPrecompilePackaging>
</PropertyGroup>
```

and marks its kernels with `[PrecompiledKernel(AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]` (or lists
profiles in `<SpawnDevPrecompileProfiles>`). After the build, the precompiler adds ONE manifest resource,
`SpawnDev.ILGPU.PrecompiledShaders.bin` (`EmbeddedShaderBundles.ResourceName`), to the library's own DLL (output and obj, so
pack, ProjectReference consumers and incremental builds all have it; a rebuild replaces it). Nothing else is needed, by the
library or by the apps that use it: the first time ILGPU looks up a kernel of that DLL for a device, it reads the DLL's
bundle once and registers the shaders matching the device (`EmbeddedShaderBundles`). Each shader is packed by itself (gzip) and
unpacked when its kernel is first compiled, so a library's other shaders cost a page no memory but their packed size (since 5.4.98;
before, the bundle was JSON, `SpawnDev.ILGPU.PrecompiledShaders.json`, which is still read). No `Configure`, no fetch, no base URL,
works in workers; each assembly carries its own, so two libraries (or a library's second kernel assembly) never collide.
A strong-name-signed assembly is refused at build (adding a resource after signing breaks the signature); use `Content` there.
Tests: `PrecompiledShaders_EmbeddedLibrary_*`, `PrecompiledShaders_BundleFormat_RoundTrips` (library `SpawnDev.ILGPU.EmbeddedShadersTestLib`).

**Rebuild the library when the shader version changes.** ILGPU uses embedded and stored shaders only when they were made by the same shader version
(`CapabilityProfile.CurrentSchemaVersion`), because a newer one fixed what older shaders compute. Others are left alone, without an error: the kernels
work, but each is compiled when it is first used, and the library's shaders are dead weight in its DLL. An app that updates SpawnDev.ILGPU across one of these lines needs a new build of the library, too:

| SpawnDev.ILGPU | Shader version |
|---|---|
| 5.4.76 to 5.4.78 | 2 |
| 5.4.79 to 5.4.94 | 3 |
| 5.4.95 | 4 |
| 5.4.96 | 7 |
| 5.4.97 | 10 |
| 5.4.98 | 11 |
| 5.4.99 | 14 |
| 5.4.100 | 15 |
| 5.4.101 to 5.4.104 | 17 |

`python Scripts/WgslScreen/embedded_shaders.py <library.dll or .nupkg> [folder]` says which version made the shaders of a library, and writes them into files.

### Matching a device: wildcards

A device's profile key carries values no build can know: warp width, max threads per group, the storage-buffer limit, the
f64 emulation mode, optional WGSL features. MEASURED 2026-12-11 (RTX 4070, Chrome): the device key was
`f64m=Ozaki|warp=32|maxtg=1024|maxsb=0|feat=shader-f16,subgroups,wgsl:packed_4x8_integer_dot_product`, and no preset key
matched it, so with exact matching NO precompiled shader (Content or Embedded) was ever used on a real device. The
precompiler therefore regenerates each kernel with each such value changed (`ProfileKeyMatch.Dimensions`: f64 mode, f64
guard, packed int8 dot, max threads, warp, binding limit, f16, subgroups): a value whose change leaves the generated shader
and its dispatch metadata byte-identical is a **wildcard** for that kernel, recorded with the artifact; a value that changes
the code ships one shader per value (f16 and subgroups follow the preset list). At runtime a shader serves a device when
the keys are equal with the shader's wildcards removed from both (`ProfileKeyMatch.Matches`), and it is registered under
the device's own key. Correctness rests on the comparison, not on a list of "safe" fields: a value is ignored only for a
kernel whose code was shown not to depend on it.

The app's ILGPU context is one of those values: a context with floating-point contraction (SpawnDev.ILGPU.ML's) puts
`ctx:fpcontract` in the device key. WGSL does not depend on it (only PTX, OpenCL and GLSL do), so it is a wildcard for WebGPU
kernels and a library's shaders match apps with or without it. Settings that DO change the code (`math=Fast`, `opt=O1`, ...)
are generated in with `<SpawnDevPrecompileContext>math=Fast</SpawnDevPrecompileContext>`.

**Explicitly grouped kernels: declare the group size.** A kernel launched with a `KernelConfig` compiles at its load's
group size; loaded without one it compiles at the default (64), and every dispatch with another group size rewrites the
shader and builds a new pipeline at first use, inside the GPU queue. Load it with the size it runs at and declare the same
size for precompilation:

```csharp
[PrecompiledKernel(AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16", GroupSize = 256)]
static void MyTiledKernel(ArrayView<float> a, ...) { ... }

var k = accelerator.LoadStreamKernel<ArrayView<float>, ...>(MyTiledKernel, new KernelSpecialization(256, null));
k(new KernelConfig(groups, 256), ...);
```

**Both halves, always together:** `GroupSize` on the attribute AND the `KernelSpecialization` on the load. `GroupSize` alone
moves the shipped shader to the specialized key while an unspecialized load asks for the plain one: every load misses and
generates at runtime. The load's specialization alone works but generates at runtime (nothing was shipped at that size).
Neither: the load hits, but each dispatch at a size other than the default rewrites the shader and builds an unprebuilt
pipeline at first use.

The shipped shader is then the one the load asks for. To build its pipeline before the first dispatch, call
`await webgpu.PrecompileAsync(MyTiledKernel, new KernelSpecialization(256, null))` for the kernels the app is about to run
(start several, then `Task.WhenAll`): the shipped shader is a hit, only the pipeline is built, and the first dispatch builds
nothing. Return visits get the same from `PrecompileStoredShadersAsync()` (what the last visit used);
`PrecompileStoredShadersAsync(includeEmbedded: true)` builds every loaded library's shipped shaders, used or not.

**When a shader misses:** set `EmbeddedShaderBundles.LogMatching = true` before the first kernel load. Each library logs once
per device how many of its embedded shaders match, and when none do, each shader's key and wildcards next to the device's
(`EmbeddedShaderBundles.Explain(assembly, deviceKey)` returns the same text).

### How it runs

1. A post-build MSBuild task (gated by `SpawnDevPrecompileShaders`) spawns an isolated `dotnet` worker that loads the just-built assembly by reflection.
2. The worker scans for `[PrecompiledKernel]` (and the global profile set), runs `ShaderCompiler.Generate` for each (kernel x profile), and writes the sidecars + manifest.
3. The build **fails** (or warns, per a strictness flag) if a declared kernel does not transpile for a declared profile - precompile errors surface at build time, not at the user's runtime.
4. At app startup the runtime fetches `manifest.json` + the referenced sidecars and registers each artifact into `ShaderArtifactCache`, so the first load of a precompiled kernel is a Layer 3 hit.

This mirrors the established `SpawnDev.BlazorJS.WebWorkers` pattern (a build-time MSBuild task gated by a `.csproj` flag).

> **Why a build tool, not a Roslyn source generator:** the transpiler consumes compiled IL (it reflects over real `MethodInfo`/IL), which a source generator does not have. The correct mechanism is a tool that reflects the BUILT assembly - the same model `WasmCompileDump` and the WebWorkers patcher use. The worker logic lives in `ShaderPrecompiler.Run` (in the library, so it is unit-testable in-process); `SpawnDev.ILGPU.Precompiler` is the thin spawnable host the `.targets` runs.

### Runtime: warming the cache (opt-in, lazy, WebWorkers-safe)

Nothing fetches at startup automatically. The consumer opts in by configuring the loader with the manifest URL and a fetch delegate, then warms kernels on demand:

```csharp
// Once, when wiring GPU work. A web worker that runs no kernels never calls this,
// so it never touches the network.
ShaderArtifactManifestLoader.Configure(
    "_shaders/manifest.json",
    async url => await http.GetByteArrayAsync(url));   // HttpClient (in the browser it uses fetch)

// Lazy, per-kernel, right before a kernel is loaded (fetches just that one artifact):
await ShaderArtifactManifestLoader.TryWarmAsync(myKernelMethodInfo, profile);
// -> the next LoadKernel is a Layer 3 cache HIT (no transpile).

// Or preload the whole matching-profile set up front:
await ShaderArtifactManifestLoader.WarmAllAsync(profile);
```

Not configuring it = pure runtime transpile (today's behavior). `fetch` is a `Func<string,Task<byte[]>>`, so the loader takes no HTTP dependency and is unit-testable with an in-memory fetch.

### Packaging: shipping the build tool

The `.targets` is auto-imported from the package `build/` folder and is gated OFF (no opt-in = unaffected). It locates the worker via `$(SpawnDevPrecompilerToolPath)`, which defaults to the package `tools/` folder and is overridable for a source/repo build:

```xml
<!-- source/repo build: point at the tool's bin output -->
<SpawnDevPrecompilerToolPath>$(RepoRoot)\SpawnDev.ILGPU.Precompiler\bin\$(Configuration)\net10.0\SpawnDev.ILGPU.Precompiler.dll</SpawnDevPrecompilerToolPath>
```

The published package bundles the `SpawnDev.ILGPU.Precompiler` worker and its dependency closure in `tools/`, so a NuGet consumer that sets `<SpawnDevPrecompileShaders>true</SpawnDevPrecompileShaders>` needs no override. A repo build packs it only with `-p:PackPrecompilerTool=true` (off by default to keep everyday packs fast); without the tool, the `.targets` fails with an error pointing at `<SpawnDevPrecompilerToolPath>`.

---

## Automatic: PersistentShaderCache

The same export / import as below, done for you in the browser. One switch, set before the WebGPU accelerator is created:

```csharp
using SpawnDev.ILGPU;

PersistentShaderCache.Enabled = true;          // opt-in, off by default
using var accelerator = await context.CreatePreferredAcceleratorAsync();   // WebGPU in the browser
// The stored shaders were imported while the accelerator was created: matching kernels load as hits (no IR, no WGSL).
```

- **Import:** once per page, inside `WebGPUAccelerator.CreateAsync`, overlapping the device setup and awaited before it returns,
  so no kernel of yours loads ahead of it. Enabling it after the accelerator exists: `await PersistentShaderCache.ImportOnceAsync()`
  before loading kernels. (`CreateFromExternalDevice` is synchronous: it starts the import without waiting.)
- **Export:** whenever ILGPU generates a shader the store lacks, the store is rewritten in the background once no new shader has
  appeared for `ExportQuietMs` (3 s; the page's first export after `FirstExportQuietMs`, 250 ms, since a tab may close soon after
  its first result). The new file replaces the old one in one step (OPFS commits on close); a page closed mid-write keeps the old one.
- **One store for the page:** every library's kernels (Codecs, ML, the app's own) go into the same file.
- **Staleness:** the file is named by the SpawnDev.ILGPU build and the app's assembly NAME, and inside it every shader carries the
  build ids of the assemblies it was generated from (below), so a kernel whose code changed is generated again, never loaded stale.
  A new deploy of the same app keeps its store (5.4.71; the name used to include the app's build id, so every deploy started every
  visitor cold), and two apps on one origin (one OPFS, e.g. a GitHub Pages user site) keep separate stores. `MaxBytes` (32 MB)
  bounds the file.
- **Aging:** a stored shader that `MaxUnusedVisits` (10) visits in a row ended without using, e.g. a kernel the app no longer has,
  is left out of the next export. Each exported shader records that count (`ShaderCacheExportEntry.UnusedVisits`: 0 when the
  exporting visit used it); `ShaderArtifactSerializer.ExportCacheTo(stream, maxUnusedVisits)` applies a limit to a manual export too.
- **Pipelines too:** the store skips the IL-to-WGSL translation; the browser still builds each kernel's pipeline at its first
  dispatch, one at a time inside the GPU queue. `await webgpuAccelerator.PrecompileStoredShadersAsync()` builds the imported
  shaders' pipelines ahead, in parallel (by default those the previous visit used), so the first dispatches find them ready
  (5.4.72). Call it after the accelerator exists, e.g. while a model loads.
  MEASURED (Chrome 159, RTX 4070, 9 heavy shaders, 2026-12-11): an async rebuild of cached pipelines on a new device takes
  1-2 ms (cold: 286 ms one at a time, 53 ms async in parallel), but its promise resolves only once the GPU process has worked
  through the work queued around it (95-208 ms behind a 256 MB upload). The lazy path waits behind the same upload, so
  awaiting the precompile costs about the GPU work queued ahead of it, not compile time.
- **MEASURED (SpawnGen, Lore, 2026-12-11, RTX 2060, Chrome, SD 1.5 768, 5.4.71):** a first visit with a new store: worst page
  block 8,492 ms (cold); the next visit: 1,733 ms (warm); a REBUILT app (new build id): 1,751 ms, still warm. Before 5.4.71
  every rebuild was cold again.
- **MEASURED (Codecs, Geordi, 2026-12-09, RTX 4070, Chrome WebGPU, Dawn's disk cache cleared):** the WebP encoder's warm-up (lossy +
  libwebp alpha, 231 kernels) took 32.6 s cold and 15.0 s with the store imported; the store was 9.9 MB and imported in 183 ms; the
  encode after it was byte-identical. The remaining time is pipeline creation and first dispatches on the new device, which the
  browser's own shader cache shortens on a real return visit.
- **Memory:** the file is streamed both ways, 1 MB at a time (`ChunkBytes`): the import parses it as it is read out of OPFS, and the
  export writes the JSON as it is produced (`ShaderArtifactSerializer.ExportCacheToAsync`). The file is never held whole in the .NET heap.
- Diagnostics: `LastImported`, `LastImportBytes`, `LastImportMs`, `LastExportBytes`; `await FlushAsync()` waits for a pending export;
  `await ClearAsync()` deletes the store.

## Desktop CUDA: CudaKernelStore

A CUDA kernel is compiled from IL to PTX in every start of a program. `CudaKernelStore` keeps the PTX on disk, one file per kernel,
and the next start loads it without the compiler:

```csharp
using SpawnDev.ILGPU;

CudaKernelStore.Enabled = true;                // opt-in, off by default; before the first kernel is loaded
```

- **Where:** `SpawnDev.ILGPU/cuda-kernels` in the user's local application data; `CudaKernelStore.Directory` changes it. Each library
  build has its own folder there. `MaxBytes` (512 MB) bounds it: past it the kernels unused for the longest time go first. The folder
  of another build that nothing has written to for `OtherBuildsMaxAge` (30 days) is deleted.
- **When a file is used:** only when everything the PTX depends on is the same: the kernel, its launch kind and specialization, the
  build of every assembly its code comes from, the values of the static fields it reads, the context's settings, the intrinsics
  registered on it (`EnableAlgorithms`), the PTX backend mode, the GPU's architecture, the PTX version, and LibDevice when the context
  uses it. A damaged file fails its checksum. In every other case the kernel is compiled as before and its file replaced.
- **Not stored:** kernels with a `SpecializedValue<T>` parameter, contexts with `StaticFieldMode.MutableStaticFields` or
  `EnableKernelInformation`.
- **Writes** run on a background thread, one at a time. `await CudaKernelStore.FlushAsync()` waits for them, `await ClearAsync()`
  deletes the store. `Hits`, `Misses`, `Saved`, `Failures` and `LastFailure` tell what it did.
- The driver still turns PTX into machine code. It keeps its own cache for that.

## Desktop OpenCL: OpenCLKernelStore

An OpenCL driver builds a kernel from its source, and not every driver keeps the result: Intel's on Windows builds everything again in every
start of a program. `OpenCLKernelStore` keeps the finished programs on disk:

```csharp
using SpawnDev.ILGPU;

OpenCLKernelStore.Enabled = true;              // opt-in, off by default; before the accelerator is created
```

- **Where:** `SpawnDev.ILGPU/opencl-kernels` in the user's local application data; `OpenCLKernelStore.Directory` changes it. Each device and
  driver version has its own folder there, bounded by `MaxBytes` (512 MB). One that no program has used for `OtherDriversMaxAge` (30 days) is deleted.
- **When a file is used:** when the complete OpenCL source, the build options, the device and the version of the driver are the same. That is all
  the driver builds from, so every kernel is stored, those with a `SpecializedValue<T>` parameter too. A damaged file fails its checksum, and a
  program the driver refuses is built again and its file replaced.
- **What it does not save:** ILGPU still generates the source from the kernel's IL in every start. `BuildTime` is the driver's part of a start:
  the time it took to build the kernels that were not in the store.
- `FlushAsync()`, `ClearAsync()`, `Hits`, `Misses`, `Saved`, `Failures` and `LastFailure` are the same as for CUDA.

## Pipelines: built ahead, and in the background

A shader (WGSL) is only half of a first dispatch; the browser still builds its pipeline. Built synchronously, that happens inside
the GPU queue at first use, one pipeline at a time. Three mechanisms keep it off the critical path:

- **Built ahead from the store (5.4.71+).** `await webgpu.PrecompileStoredShadersAsync()` builds, in parallel, the pipelines of
  the shaders the previous visit used: stored shaders, the libraries' embedded shaders the visit used (5.4.73, recorded in the
  store as `EmbeddedUsed`), and (5.4.75) every group size a shader was dispatched at. An explicitly grouped kernel loaded without a
  `KernelSpecialization` compiles at the default group size and a dispatch at another size rewrites its WGSL; the store records
  those sizes (`GroupSizes`) and the warm-up replays the same rewrite, so such a kernel pays only its first-ever visit, with no
  call-site change. `includeEmbedded: true` also builds every loaded library's embedded shaders, used or not.
- **Built ahead for the kernels about to run.** `await webgpu.PrecompileAsync(kernel, new KernelSpecialization(256, null))` (or
  `PrecompileAsync(kernel, groupDim)` / `PrecompileAutoGroupedAsync(kernel)`) builds exactly one kernel's pipeline; start several
  and `Task.WhenAll` them on a first visit. You need not wait for them: start them together with a download, and launch when the
  data is there. A launch that comes before the build is done waits for the rest of it (5.4.97; it started the same build again
  before). `webgpu.BuildingPipelineCount` says how many are not ready, for a progress line. A plan that is captured
  (`BeginDispatchCapture`) needs the finished pipeline: await the task before you capture.
- **Built in the background otherwise (5.4.74, on by default).** `WebGPUBackend.DeferPipelineBuilds`: a pipeline nothing built
  ahead is built with `createComputePipelineAsync`, and the dispatch batches that use it wait in a queue while the host keeps
  recording, so every new pipeline of a run builds in parallel. While work is queued, every queue operation on the device
  (submits, uploads, readbacks, buffer destroys, image copies, including other code's) waits behind it, so the order the app
  issued is the order the GPU sees; an error in a queued batch is thrown at the next `SynchronizeAsync`. MEASURED (SD 1.5, Chrome,
  RTX 2060, a true first visit): first UNet call 7,554 -> 3,621 ms; a warm visit costs ~0.15 s when a few pipelines still go this
  way. `DeferPipelineBuilds = false` turns it off (for bisecting). Diagnostics on `ilgpuWebGPUPlan`: `deferredPipelines`,
  `deferredBatches`, `deferredLabels` (the kernels built this way: on a warm visit, the ones nothing prebuilt),
  `destroysDeferred` / `destroysDeferredDone`.

## Persisting a session's shaders

For an app that compiles the same kernels on every start (a browser extension's content script runs once per page; an ML app loads the same model every session), the shaders one session compiled can be saved and handed to the next. No build step involved - it captures whatever this session actually compiled, on this device.

```csharp
using SpawnDev.ILGPU;

// End of a session (or after warm-up): the WebGPU shaders compiled or imported so far, as compact JSON.
string json = ShaderArtifactSerializer.ExportCache();
await SaveSomewhereAsync(json);   // OPFS, IndexedDB, extension storage, ...

// Next session, BEFORE loading kernels:
int registered = ShaderArtifactSerializer.ImportCache(await LoadAsync());
// Matching kernels now load as early hits (no IR, no WGSL generation).
```

- An export records `ShaderArtifactSerializer.LibraryVersion` (this build's informational version). An import from any other build registers nothing (returns 0): the generator or the dispatch metadata may have changed, and a stale artifact is never trusted.
- Each entry also records the assemblies its shader was generated from, name and build id (5.4.54): the kernel's own, those
  of every method in its call closure (walked from the IL, so helpers that the optimizer inlined count), those of the generic
  arguments, and SpawnDev.ILGPU's. A lookup uses an imported shader only while all of them are the same build; after a rebuild
  of the kernel or of a helper it calls the shader is dropped and generated again (`ShaderArtifactCache.StaleRejected`).
  The cache key alone (kernel signature, device profile, library version) does not see a kernel's body, so without this an
  app rebuilt with a changed kernel would have loaded the old shader. Framework assemblies are stamped as a whole (a .NET
  update regenerates); a kernel whose closure cannot be walked is not exported.
- It also records the values of the static fields the kernel's code reads (5.4.96): ILGPU compiles a `static readonly` value into the
  kernel as a constant, and one that is computed at startup can differ in the next session. A shader with other values is dropped and
  generated again. Kernels of a context with `StaticFieldMode.MutableStaticFields` are neither stored nor read from the store.
- Entries are keyed by device profile; an entry for a different profile than the active device simply never matches, and the runtime transpiler stays the fallback.
- Kernels whose identity changes every session are left out (`ShaderArtifactSerializer.IsExportable(kernelId)` tells which identities export: static kernels and `DelegateSpecialization` kernels).
- MEASURED: the store for two depth models (131 kernels) is about 3 MB of WGSL.
- With many kernels the export is megabytes: write it straight to storage with `ShaderArtifactSerializer.ExportCacheTo(stream)`
  and read it back with `ImportCacheFrom(stream)` / `await ImportCacheFromAsync(stream)` (5.4.54), which never hold it as one
  string (the string forms hold it twice over while encoding it).
- The raw form is `ShaderArtifactCache.Snapshot()` / `ShaderArtifactCache.Register(kernelId, profileKey, specKey, artifact)`.

---

## Correctness invariants

1. **Profile-keyed, profile-matched, fallback-on-miss.** An artifact is valid only for devices whose profile matches, apart from the values the build showed its code does not depend on (its wildcards, above). A `shader-f16` artifact is wrong on a non-f16 device, so the runtime matches profiles and falls back to runtime generation on any mismatch.
2. **Byte-identical to runtime.** Offline generation for profile P equals what the live backend emits for a device matching P. The generators read capabilities only through `CapabilityProfile` (structural guard), so this holds by construction.
3. **Deterministic + versioned.** `(IL, profile)` produces identical bytes; artifacts carry a profile schema + codegen version, and a version mismatch is treated as a miss (never trusted).
4. **Opt-in only.** Master `.csproj` flag off = today's exact behavior.

## The runtime transpiler stays - deliberately

SpawnDev.ILGPU generates kernels **dynamically**: Lambda Kernels (captured scalars), DelegateSpecialization (one kernel, many ops), and above all the ML layer transpiling ONNX graphs into kernels at runtime (you cannot precompile a kernel that does not exist until a graph is loaded). So this fork is **AOT + runtime fallback**, never AOT-only: precompile the static/hot kernels for the determinism win, and keep the runtime IL-to-shader transpiler alive for the dynamic long tail and for unknown/un-profiled devices. The fallback is a load-bearing capability, not a stopgap. (This is where we deliberately diverge from upstream ILGPU's AOT-only direction; see `Plans/precompiled-shaders.md` 6.1.)

---

## See also

- Design + locked decisions: `Plans/precompiled-shaders.md`
- Capability gating for backend selection: `Docs/capabilities-and-backend-selection.md`
- WebGPU codegen internals: `SpawnDev.ILGPU/WebGPU/CLAUDE.md`
- Cache-key lesson (never `GetHashCode` for identity): `SpawnDev.ILGPU/Wasm/CLAUDE.md`
