using Microsoft.AspNetCore.Components.Web;
using Microsoft.AspNetCore.Components.WebAssembly.Hosting;
using SpawnDev;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.Cryptography;
using SpawnDev.ILGPU.Demo;
using SpawnDev.ILGPU.Demo.Shared;
using SpawnDev.ILGPU.Demo.UnitTests;
using SpawnDev.ILGPU.P2P;
using SpawnDev.ILGPU.WebGPU.Backend;

// Print build timestamp so we can verify we're running the right build via browser console
Console.WriteLine($"[SpawnDev.ILGPU.Demo] Build: {BuildTimestamp.Value}");

// Register the demo's P2P kernels with the P2PKernelSerializer allowlist at boot,
// so any peer acting as coordinator OR worker can dispatch / resolve them without
// each page having to remember to call RegisterKernelType first. Without this, the
// worker's ResolveKernel fails, the dispatcher reports "execution failed on peer"
// and retries into exhaustion — visible in the demo as a fast-fail on the first
// distributed benchmark dispatch.
P2PKernelSerializer.RegisterKernelType(typeof(P2PDemoKernels));

var builder = WebAssemblyHostBuilder.CreateDefault(args);

// Ensure WebGPU verbose logging is disabled during Blazor unit tests
WebGPUBackend.VerboseLogging = false;

// Demo opts in to BrowserRTCPeerConnection's per-tick diagnostic flags so
// PMT P2PSwarm.TwoTab_PeerDiscovery can probe wire-close paths via JS globals.
// Production consumers leave this off (default) - the per-tick writes add JS
// interop overhead and aren't needed unless investigating wire-close issues.
SpawnDev.RTC.Browser.BrowserRTCPeerConnection.DiagnosticsEnabled = true;
builder.Services.AddSpawnJSRuntime(out var JS);
//JS.Verbose = true;
// Opt-in via ?watchdispose=1 on the URL. This captures a full System.Diagnostics.StackTrace(true)
// on EVERY SpawnJSObject / SpawnJSObjectReference / HeapView construction - invaluable for finding
// undisposed interop handles, but heavy enough to push slow tests past the harness timeout
// MEASURED on BFloat16_RadixSort_Descending_MinimalDump (WebGPU, same machine/session):
//   watcher ON  -> 32,665 ms  => harness records "Test exceeded timeout of 30000ms"
//   watcher OFF ->  4,326 ms  => Success
// A 7.5x slowdown, enough to turn passing tests into spurious timeouts. Turn it on when hunting
// a leak (?watchdispose=1), not by default.
SpawnJSRuntime.EnableIDisposableWatcher =
    JS.Get<string>("location.search")?.Contains("watchdispose=1", StringComparison.OrdinalIgnoreCase) ?? false;
// PlaywrightMultiTest asks what is in use after a collection when a test has made the page's heap grow
JS.Set("pageMemoryInUse", new FuncCallback<double>(() => GC.GetTotalMemory(true)));
builder.Services.AddPlatformCrypto();

// P2P: WebTorrent client
builder.Services.AddSingleton(sp =>
    new SpawnDev.WebTorrent.WebTorrentClient());

// P2P: Shared swarm service - holds the active compute swarm for all pages
builder.Services.AddSingleton<SpawnDev.ILGPU.Demo.Shared.Services.P2PSwarmService>();

builder.Services.AddSingleton<WebGPUTests>();
builder.Services.AddSingleton<WebGPUNoSubgroupsTests>();

builder.Services.AddSingleton<WasmTests>();
builder.Services.AddSingleton<WebGLTests>();
builder.Services.AddSingleton<DefaultTests>();

// ─── P2P backend ON HOLD (core-6 focus). Uncomment to re-enable the P2P tests.
//     Discovery is registration-only (the /tests page no longer scans the assembly),
//     so commenting these out removes them from the browser test run. ───────────────
// builder.Services.AddSingleton<SpawnDev.ILGPU.Demo.Shared.UnitTests.P2PLogicTests>();  // 169 P2P logic/dispatch tests
// builder.Services.AddSingleton<WasmP2PBrowserTests>();                                  // 180s real-WebRTC two-popup tests


builder.Services.AddScoped(sp => new HttpClient { BaseAddress = new Uri(builder.HostEnvironment.BaseAddress) });
builder.Services.AddSingleton<SpawnDev.ILGPU.Services.ShaderDebugService>();

builder.RootComponents.Add<App>("#app");
builder.RootComponents.Add<HeadOutlet>("head::after");

var host = builder.Build();

// Stage-3d dual-mode CI: when PMT launches the test page with ?wasmsimd=off (set by
// PMT_WASM_SIMD=off), force the Wasm SCALAR path for the whole sweep so the suite runs in
// scalar mode on SIMD hardware — the cross-mode oracle for every in-class kernel. Read BEFORE
// any kernel compiles. (The Wasm SIMD gate tests toggle Force* themselves and are unaffected.)
{
    var nav = host.Services.GetRequiredService<Microsoft.AspNetCore.Components.NavigationManager>();
    if (nav.Uri.Contains("wasmsimd=off", StringComparison.OrdinalIgnoreCase))
    {
        SpawnDev.ILGPU.Wasm.Backend.WasmBackend.ForceScalar = true;
        // Prefix "[Wasm" so PMT's console hook captures this marker to the run's console log (proof the
        // scalar-mode sweep actually engaged, vs the query being lost across the COI service-worker reload).
        Console.WriteLine("[Wasm-SIMD-Mode] PMT_WASM_SIMD=off -> WasmBackend.ForceScalar=true (scalar-mode sweep engaged)");
    }
    // PMT_WASM_SCF=off: the state machine for every Wasm function (A/B of WasmStructuredControlFlow.cs)
    if (nav.Uri.Contains("wasmscf=off", StringComparison.OrdinalIgnoreCase))
    {
        SpawnDev.ILGPU.Wasm.Backend.WasmBackend.StructuredControlFlow = false;
        Console.WriteLine("[Wasm-SCF-Mode] PMT_WASM_SCF=off -> WasmBackend.StructuredControlFlow=false (state-machine sweep engaged)");
    }
    // PMT_WASM_HOMES=off: no buffer homes in the Wasm linear memory (WasmAccelerator.KeepBuffersResident)
    if (nav.Uri.Contains("wasmhomes=off", StringComparison.OrdinalIgnoreCase))
    {
        SpawnDev.ILGPU.Wasm.WasmAccelerator.KeepBuffersResident = false;
        Console.WriteLine("[Wasm-Homes-Mode] PMT_WASM_HOMES=off -> WasmAccelerator.KeepBuffersResident=false (homes-off sweep engaged)");
    }
    // PMT_WEBGPU_VERIFY=on: every WebGPU launch checks its packed scalars and argument layout (WebGPUBackend.VerifyScalarPacking)
    if (nav.Uri.Contains("webgpuverify=on", StringComparison.OrdinalIgnoreCase))
    {
        SpawnDev.ILGPU.WebGPU.Backend.WebGPUBackend.VerifyScalarPacking = true;
        Console.WriteLine("[WebGPU-Verify-Mode] PMT_WEBGPU_VERIFY=on -> WebGPUBackend.VerifyScalarPacking=true (verifying sweep engaged)");
    }
}

await host.Services.StartBackgroundServices();

await host.RunAsync();
