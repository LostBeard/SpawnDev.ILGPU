using Microsoft.Extensions.DependencyInjection;
using SpawnDev.SpawnJS.Cryptography;
using SpawnDev.ILGPU.Demo.Shared.UnitTests;   // P2PLogicTests (re-enable block below)
using SpawnDev.ILGPU.DemoConsole.P2PTests;     // console P2P folder (re-enable block below)
using SpawnDev.UnitTesting;

try
{
    // Autolykos2 (Ergo) throughput benchmark - see Autolykos2Bench.cs header for options and
    // why the number it prints must come from a published Release build, not `dotnet run`.
    if (args.Length > 0 && args[0] == "autolykos2-bench")
        return await Autolykos2Bench.Run(args);

    // 5.4.66: does the OpenCL driver enforce CL_DEVICE_MAX_MEM_ALLOC_SIZE (Accelerator.MaxBufferLengthInBytes on OpenCL)?
    // 2026-12-08: Wasm module size of any kernel method (external assemblies too), for the V8 function-size limit.
    if (args.Length > 0 && args[0] == "wasm-size-ext")
        return await WasmSizeProbe.Run(args);

    // the same for OpenCLKernelStoreTests: `opencl-kernel-store-start <folder> <forward|backward>`
    if (args.Length > 2 && args[0] == "opencl-kernel-store-start")
        return await OpenCLKernelStoreTests.StartOnceAsync(args[1], args[2] == "backward");

    // one start of a program for CudaKernelStoreTests, which starts it twice: `cuda-kernel-store-start <folder>`
    if (args.Length > 1 && args[0] == "cuda-kernel-store-start")
        return await CudaKernelStoreTests.StartOnceAsync(args[1]);

    if (args.Length > 0 && args[0] == "cl-max-alloc-probe")
        return await ClMaxAllocProbe.Run(args);

    // 5.4.18 strict-float default vs EnableFloatingPointContraction on CUDA/OpenCL (measured cost). Release build.
    if (args.Length > 0 && args[0] == "fma-ab")
        return await FmaContractionBench.Run(args);

    // Offline PTX of BackendTestBase.NestedLoopDoWhileKernel (no CUDA device used): `ptx-dump [O0|O1|O2] [out.ptx]`.
    if (args.Length > 0 && args[0] == "launcher-il-dump")
        return await LauncherIlDump.Run(args);
    // IntrinsicMath.Accurate on CUDA without LibDevice vs the host, with the PTX written out: `accurate-math-probe [outDir]`.
    if (args.Length > 0 && args[0] == "accurate-math-probe")
        return await AccurateMathProbe.Run(args);
    if (args.Length > 0 && args[0] == "ptx-dump")
        return await PtxDump.Run(args);
    // NVVM / libdevice probe (CPU only): `nvvm-probe`.
    if (args.Length > 0 && args[0] == "nvvm-probe")
        return await NvvmProbe.Run(args);
    if (args.Length > 0 && args[0] == "ptx-variant-run")
        return await PtxVariantProbe.Run(args);
    // Offline WGSL of the F64 Ieee ops kernel in each emulation mode, for naga: `ieee-wgsl <outDir>`. No browser.
    if (args.Length > 0 && args[0] == "ieee-wgsl")
        return await IeeeWgslDump.Run(args);

    // CPU per-launch latency probe (GGUFDecodeKVCache slowness). No browser, no ML.
    if (args.Length > 0 && args[0] == "cpu-launch-lat")
        return await CpuLaunchLatencyProbe.Run(args);

    // Offline WGSL dump of QInt4 vs FP4 radix kernels (WebGPU-only QInt4 mis-sort). No browser.
    if (args.Length > 0 && args[0] == "addr-helper-wgsl")
        return await AddrHelperWgslProbe.Run(args.Length > 1 ? args[1] : "AddrHelperKernel");
    if (args.Length > 0 && args[0] == "qint4-radix-wgsl")
        return await QInt4RadixWgslDump.Run();

    if (args.Length > 0 && args[0] == "fp4-helper-wgsl")
        return await Fp4HelperWgslDump.Run();

    // Offline WGSL dump: odd-width auto-grouped Index2D kernel, WebGPU with vs without subgroups. No browser.
    if (args.Length > 0 && args[0] == "lane2d-wgsl")
        return await Lane2DWgslDump.Run();
    // Offline GLSL dump: struct-field read vs whole-element copy (WebGL field read returned 0). No browser.
    if (args.Length > 0 && args[0] == "struct-field-glsl")
        return await StructFieldGlslDump.Run();
    if (args.Length > 0 && args[0] == "fp4-helper-glsl")
        return await Fp4HelperGlslDump.Run();

    // Offline GLSL size/compile-time measurement for Autolykos2.GenerateDatasetKernel - checks
    // whether the WebGL struct-field TF fix pushed the already-Blake2b-heavy shader into
    // ANGLE compile-time blowup territory. No browser needed.
    if (args.Length > 0 && args[0] == "autolykos2-dataset-glsl")
        return await Autolykos2DatasetGlslDump.Run();

    if (args.Length > 0 && args[0] == "fp4-helper-ptx")
        return await Fp4HelperPtxDump.Run();

    if (args.Length > 0 && args[0] == "fp4-helper-wasm")
        return await Fp4HelperWasmDump.Run();

    // Offline WGSL/GLSL dump of the FromRawBits sub-word decode (browser construction gap). No browser.
    if (args.Length > 0 && args[0] == "fromrawbits-dump")
        return await FromRawBitsDump.Run();

    // Offline WGSL/GLSL dump of one emulated-double op per kernel, for per-op compile-cost timing.
    if (args.Length > 0 && args[0] == "f64-op-cost")
        return await F64OpCostProbe.Run(args);

    // Cost of an integer operation in a kernel loop (division by a constant, by a run-time value, shifts): uses the GPU.
    if (args.Length > 0 && args[0] == "int-op-cost")
        return await IntOpCostProbe.Run(args);

    // Does Context.ClearCache(Default) change the WGSL of kernels compiled after it? Offline, no GPU (ClearCacheWgslProbe.cs).
    if (args.Length > 0 && args[0] == "clearcache-wgsl")
        return ClearCacheWgslProbe.Run(args);

    // OpenCL C + PTX of the 16-byte shared-memory kernels (BackendTestBase.VecSharedMemory): `vec-shared-dump [outDir]`.
    if (args.Length > 0 && args[0] == "vec-shared-dump")
        return await VecSharedCodeDump.Run(args);
    // Offline WGSL/GLSL/Wasm dump of any BackendTestBase kernel method (KernelDump.cs).
    if (args.Length > 0 && args[0] == "kernel-dump")
        return await KernelDump.Run(args);

    // Offline Wasm compile dump (H8 shared-alloca audit). No browser, no dispatch.
    if (args.Length > 0 && args[0] == "wasm-dump")
        return await WasmCompileDump.Run();

    // Offline Wasm local-array (new float[]) miscompile dump (Tuvok 2026-06-21).
    if (args.Length > 0 && args[0] == "local-array-dump")
        return await LocalArrayDump.Run();

    // CUDA PTX dump for a warp-shuffle GEMV (Tuvok decode-GEMV perf, 2026-06-21).
    if (args.Length > 0 && args[0] == "warp-reduce-gemv-ptx")
        return await WarpReduceGemvPtxDump.Run();

    // CUDA graph capture/replay correctness + dispatch-savings proof for the new
    // CudaStream.BeginCapture/EndCapture + CudaGraph API (Tuvok decode dispatch, 2026-06-22).
    if (args.Length > 0 && args[0] == "cuda-graph-capture")
        return await CudaGraphCaptureProof.Run();

    // Repro for the device-local dynamically-indexed array codegen gap that caps the
    // universal per-query attention (Tuvok, 2026-06-22). Captures the real CUDA JIT error.
    if (args.Length > 0 && args[0] == "local-array-dyn")
        return await LocalArrayDynamicIndexRepro.Run();

    // Does a compile-time-constant head dim D scalar-replace the new float[D] attention
    // accumulator into registers (no .local)? Characterizes the LoopUnrolling cap cliff
    // for Tuvok's register per-query attention lever (2026-06-23).
    if (args.Length > 0 && args[0] == "specialize-d-probe")
        return await SpecializeDRegisterProbe.Run();

    // Offline WGSL dump of the register-attention shape that makes an invalid WebGPU pipeline
    // (const-16 register array + Warp.ShuffleXor in a kv loop; Tuvok 2026-06-23).
    if (args.Length > 0 && args[0] == "register-attn-wgsl")
        return await RegisterAttnWgslProbe.Run();

    // Verify ILGPU emits ld.global.v4 for a 16-byte-aligned struct load (decode GEMV
    // vectorized-load lever, Tuvok 2026-06-22).
    if (args.Length > 0 && args[0] == "vectorized-load-ptx")
        return await VectorizedLoadPtxDump.Run();

    // WGSL counterpart: does a 16-byte struct-of-4 view via AsAligned16() emit a vec4 (128-bit)
    // load on WebGPU, or flatten to scalar array<f32>? Seven's GEMM-core 128-bit-load spike (2026-07-01).
    if (args.Length > 0 && args[0] == "vectorized-load-wgsl")
        return await VectorizedLoadWgslProbe.Run();

    // Offline Wasm +inf codegen probe (Tuvok finding #2). No browser, no dispatch.
    if (args.Length > 0 && args[0] == "wasm-inf")
        return await WasmInfProbe.Run();

    // Offline Wasm SIMD128 emitter probe (SIMD port Phase 1). Hand-builds a v128 module and writes
    // it for wasm-validate/wasm2wat verification. No browser, no dispatch.
    if (args.Length > 0 && args[0] == "wasm-simd-probe")
        return await WasmSimdProbe.Run(args);

    // Wasm SIMD128 Phase 2 decision-gate A/B: emit scalar + f32x4 FMA-fold kernels + a Node harness
    // (run-bench.mjs) that times scalar-vs-SIMD on the same ALU-dense workload. No browser.
    if (args.Length > 0 && args[0] == "simd-bench-emit")
        return await WasmSimdBench.Run(args);

    // Wasm SIMD128 Phase 3 Stage-3a: validate the uniformity analysis on real kernel IR. No browser.
    if (args.Length > 0 && args[0] == "simd-analyze")
        return await WasmSimdAnalyzeProbe.Run();

    // Wasm SIMD128 Phase 3 Stage-3a STRUCTURAL gate: ForceSimd-compile real elementwise kernels,
    // assert a kernel_simd export is emitted + write each module for wasm-validate. No browser.
    if (args.Length > 0 && args[0] == "wasm-simd-emit-gate")
        return await WasmSimdEmitGateProbe.Run(args);

    // Offline dump of GridGroupDimensionKernel Wasm (debug the explicit-KernelConfig GlobalIndex bug).
    if (args.Length > 0 && args[0] == "wasm-gridgroup-dump")
        return await WasmGridGroupDumpProbe.Run(args);

    // Desktop repro for generic INumber<T> Half/bf16 codegen gaps (CUDA bf16 + OpenCL scalar param).
    if (args.Length > 0 && args[0] == "generic-precision-repro")
        return await GenericPrecisionRepro.Run();

    // FP8 conversion verification (CPU/managed) — E5M2 idempotence + decode reference + specials.
    if (args.Length > 0 && args[0] == "fp8-verify")
        return await Float8Repro.Run();

    // FP4 conversion verification (CPU/managed + CPU/CUDA/OpenCL kernel) — E2M1 idempotence +
    // decode reference + exact values + overflow saturation + generic INumber relu kernel.
    if (args.Length > 0 && args[0] == "fp4-verify")
        return await Float4Repro.Run();

    // Packed 4-bit storage allocation foundation: ArrayView<QInt4> = ceil(N/2) bytes.
    if (args.Length > 0 && args[0] == "packed-alloc-verify")
        return await PackedAllocVerify.Run();

    // Packed QInt4 nibble LOAD end-to-end (CPU/CUDA/OpenCL): y[i] = (int)x[i].
    if (args.Length > 0 && args[0] == "packed-qint4-verify")
        return await PackedQInt4Verify.Run();

    // Packed QInt4 nibble STORE (CUDA/OpenCL atomic-word-RMW; CPU fail-loud): dst[i] = (QInt4)src[i].
    if (args.Length > 0 && args[0] == "packed-qint4-store-verify")
        return await PackedQInt4StoreVerify.Run();

    // FP8 conversions vs the ml_dtypes reference (float8_e4m3fn / e5m2) - answers the
    // overflow-convention question flagged in Float8E4M3.cs with evidence.
    if (args.Length > 0 && args[0] == "fp8-oracle")
        return await Float8OracleCompare.Run(args);

    // bf16 + Half conversions vs ml_dtypes.bfloat16 / numpy.float16 (exhaustive, all 65536 patterns).
    if (args.Length > 0 && args[0] == "bf16-f16-oracle")
        return await LowPrecisionOracleCompare.Run(args);

    // Generic in-kernel float<->T conversion (Tuvok's PrecisionConvert ask) on desktop backends.
    if (args.Length > 0 && args[0] == "precision-convert")
        return await GenericConvertRepro.Run();

    // Offline WGSL generation probe (precompiled-shaders Layer 1). No device/browser.
    if (args.Length > 0 && args[0] == "shader-gen")
        return await ShaderGenDump.Run();

    // Offline bf16 ExtractRadixBits WGSL dump (emulated-f16 profile = the failing bf16 radix path).
    if (args.Length > 0 && args[0] == "bf16-radix-emit")
        return await BF16RadixWgslProbe.Run();

    // Offline subgroup/warp reduce probe (work-order #1). Confirms the high-level reduce API
    // lowers to native subgroupAdd with subgroups, shared-mem fallback without. No device/browser.
    if (args.Length > 0 && args[0] == "subgroup-reduce")
        return await SubgroupReduceProbe.Run(args);

    // Emit the real generated inclusive-scan kernel(s) for the pure-Node repro harness.
    if (args.Length > 0 && args[0] == "scan-emit")
        return await WasmScanEmit.Run(args.Length > 1 ? args[1] : @"D:\users\tj\Projects\SpawnDev.ILGPU\wasm-scan-repro");

    // Emit the real radix-sort kernels (pass1/scan/pass2) for the full-pipeline Node repro.
    if (args.Length > 0 && args[0] == "radix-emit")
        return await WasmScanEmit.Run(args.Length > 1 ? args[1] : @"D:\users\tj\Projects\SpawnDev.ILGPU\wasm-radix-repro", radix: true);

    // Emit the in-kernel single-value ExclusiveScan exerciser (item-2 validation harness).
    if (args.Length > 0 && args[0] == "inkernel-emit")
        return await WasmInKernelScanEmit.Run(args.Length > 1 ? args[1] : @"D:\users\tj\Projects\SpawnDev.ILGPU\SpawnDev.ILGPU\SpawnDev.ILGPU\Wasm\repro\wasm-inkernel-scan-repro");

    // Precompiled-shaders Layer 2 serialization round-trip (sidecar + manifest). No device/browser.
    if (args.Length > 0 && args[0] == "shader-roundtrip")
        return ShaderArtifactRoundTrip.Run();

    // Precompiled-shaders Layer 2 end-to-end: build-time precompile -> emit -> runtime load. No browser.
    if (args.Length > 0 && args[0] == "precompile-e2e")
        return ShaderArtifactRoundTrip.RunPrecompileE2E();

    var services = new ServiceCollection();
    services.AddPlatformCrypto();
    services.AddSingleton<SpawnDev.WebTorrent.WebTorrentClient>();
    var sp = services.BuildServiceProvider();

    // Registration-only test discovery. Replaces the old `findAll` reflection scan,
    // which was load-order fragile (it silently missed standalone Demo.Shared test
    // classes like P2PLogicTests). Every desktop test class is listed explicitly here;
    // to gate a class off, comment its line out.
    // false: without it the constructor lists the tests of every loaded assembly (about 0.8 s)
    var runner = new UnitTestRunner(sp, false);
    var testTypes = new[]
    {
        typeof(CPUTests),
        typeof(VelocityTests),   // the SIMD CPU backend (Vector128) as a lane: all 731 pass or skip (Plans/velocity-as-production-cpu-backend-2026-10-20.md)
        typeof(VelocityScalar2Tests),   // the two-lane scalar Velocity device (the first one Context.Builder.Velocity() registers): first full run 2026-10-26 737/1/57, the 1 a 4-lane-warp test that now skips
        typeof(VelocityVector256Tests),   // Velocity with 256-bit vectors (eight lanes per warp): the device AllAccelerators picks where AVX2 runs it (5.4.23, VelocityContextExtensions.PreferredDeviceType)
        // typeof(VelocityVector512Tests),   // Velocity with 512-bit vectors (sixteen lanes per warp)
        typeof(CudaTests),
        typeof(CudaNoLibDeviceTests),   // the same suite on CUDA without the toolkit's LibDevice (driver-only machines; NV1080 gate 2026-12-13)
        typeof(CudaKernelStoreTests),   // PTX kept on disk between two starts
        typeof(OpenCLKernelStoreTests),   // the same for the programs an OpenCL driver built
        typeof(OpenCLTests),
        typeof(AcceleratorRequirementsTests),
        typeof(FixedPointTests),   // host: text and conversions of the fixed-point types
        typeof(CudaGroupFunctionTests),   // CUDA's scans and reductions over a group on the CPU accelerator, without a GPU
        typeof(PrecompileWorkFolderTests),
        typeof(CuRandTests),
        typeof(NvJpegTests),
        typeof(UnsupportedKernelFeatureExceptionTests),
        typeof(OptimizationLevelO2Tests),
        typeof(VelocityVectorCodeTests),   // shifts lane by lane, and that the JIT inlines the operations into a kernel
        typeof(VelocityMathTests),   // exp, log, sin, tanh and pow against double, over all of float
        typeof(VelocityLaunchTests),   // short launches, and what a launch costs beside its work
        typeof(VelocityUniformValuesTests),   // what is the same in every lane is computed once
        typeof(VelocityStructValuesTests),
        typeof(ShaderGenerationDepthTests),   // shader generation on a small stack (a long kernel overflowed the browser's stack)   // kernels at OptimizationLevel.O2 (every lane runs at the default O1); the OpenCL one is in OpenCLTests
        typeof(VelocityLocalLimitTests),   // a Velocity kernel with more IR values than IL has locals

        // Tier 2 (production-scale) Autolykos2 correctness, ~2GB real dataset - NOT registered by
        // default (this repo has no opt-in/category mechanism, so "commented out" is how a heavy
        // test stays out of the default sweep, same convention as the P2P block below). Uncomment
        // this line to run it, then scope to just this class since it's real GPU memory pressure:
        //   PMT_FILTER=Autolykos2Mainnet dotnet test PlaywrightMultiTest/PlaywrightMultiTest.csproj
        // typeof(Autolykos2MainnetScaleTests),

        // ─── P2P backend ON HOLD (core-6 focus). Uncomment this block to re-enable
        //     every P2P unit test in one place. ───────────────────────────────────
        // typeof(P2PLogicTests),               // 169 backend-agnostic P2P logic/dispatch tests
        // typeof(CorePipelineTests),
        // typeof(MultiPeerTests),
        // typeof(P2PBinaryFrameTests),
        // typeof(SecurityTests),
        // typeof(StressTests),
        // typeof(Bep46PropagationTests),
        // typeof(RealWebRtcPipelineTests),
        // typeof(StrictFloat64WireTests),
    };
    // Every desktop test is a process of its own. Listing reads the attributes of the 1,100+ methods of every class, so a process that
    // was started for one test only registers the classes: ConsoleRunner then resolves that test by its name.
    if (args.Length == 0) runner.SetTestTypes(testTypes);
    else runner.RegisterTestTypes(testTypes);

    // NOTE: LocalTrackerFixture disabled by TJ on 2026-05-21 11-14 due to the massive perforamnce hit
    // tests take and it should cleanly fallback to the live hub.spawndev.com tracker
    // anyways. When it was enabled it started every single test causign a full test run to take ~3 hours.
    // 
    // Start the local P2P tracker once before any tests run. Tests that don't need it
    // are unaffected; real - WebRTC tests use LocalTrackerFixture.GetTrackerUrl() which
    // falls back to hub.spawndev.com when the local tracker isn't available.
    //await LocalTrackerFixture.InitAsync();

    // PMT_CUDA_STORE=<folder>: every CUDA test takes its kernels from CudaKernelStore in that folder. Run the Cuda lanes twice: the
    // second run executes stored kernels only. What each process loaded and compiled goes into <folder>-runs.
    if (Environment.GetEnvironmentVariable("PMT_CUDA_STORE") is { Length: > 0 } storeFolder && !args.Any(a => a.Contains("CudaKernelStore")))
    {
        SpawnDev.ILGPU.CudaKernelStore.Directory = storeFolder;
        SpawnDev.ILGPU.CudaKernelStore.Enabled = true;
        AppDomain.CurrentDomain.ProcessExit += (_, _) =>
        {
            SpawnDev.ILGPU.CudaKernelStore.FlushAsync().Wait(5000);
            var (hits, misses) = (SpawnDev.ILGPU.CudaKernelStore.Hits, SpawnDev.ILGPU.CudaKernelStore.Misses);
            Directory.CreateDirectory(storeFolder + "-runs");
            File.WriteAllText(Path.Combine(storeFolder + "-runs", $"{DateTime.UtcNow:HHmmssfff}-{Environment.ProcessId}.txt"),
                $"{string.Join(" ", args)}\t{hits}\t{misses}\t{SpawnDev.ILGPU.CudaKernelStore.Saved}\t{SpawnDev.ILGPU.CudaKernelStore.Failures}\t{SpawnDev.ILGPU.CudaKernelStore.LastFailure}");
        };
    }

    // PMT_OPENCL_STORE=<folder>: the same for the OpenCL lanes and OpenCLKernelStore
    if (Environment.GetEnvironmentVariable("PMT_OPENCL_STORE") is { Length: > 0 } clStoreFolder && !args.Any(a => a.Contains("OpenCLKernelStore")))
    {
        SpawnDev.ILGPU.OpenCLKernelStore.Directory = clStoreFolder;
        SpawnDev.ILGPU.OpenCLKernelStore.Enabled = true;
        AppDomain.CurrentDomain.ProcessExit += (_, _) =>
        {
            SpawnDev.ILGPU.OpenCLKernelStore.FlushAsync().Wait(5000);
            Directory.CreateDirectory(clStoreFolder + "-runs");
            File.WriteAllText(Path.Combine(clStoreFolder + "-runs", $"{DateTime.UtcNow:HHmmssfff}-{Environment.ProcessId}.txt"),
                $"{string.Join(" ", args)}\t{SpawnDev.ILGPU.OpenCLKernelStore.Hits}\t{SpawnDev.ILGPU.OpenCLKernelStore.Misses}\t{SpawnDev.ILGPU.OpenCLKernelStore.Saved}\t{SpawnDev.ILGPU.OpenCLKernelStore.Failures}\t{SpawnDev.ILGPU.OpenCLKernelStore.LastFailure}");
        };
    }

    await ConsoleRunner.Run(args, runner);
}
catch (Exception ex)
{
    Console.Error.WriteLine($"[DemoConsole] Fatal: {ex}");
    return 1;
}
return 0;
