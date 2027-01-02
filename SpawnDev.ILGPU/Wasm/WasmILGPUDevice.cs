// ---------------------------------------------------------------------------------------
//                               SpawnDev.ILGPU.Wasm
//                    WebAssembly Compute Backend for Blazor WebAssembly
//
// File: WasmILGPUDevice.cs
// ---------------------------------------------------------------------------------------

using global::ILGPU;
using global::ILGPU.Runtime;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.ILGPU.Wasm.Backend;

namespace SpawnDev.ILGPU.Wasm
{
    /// <summary>
    /// Represents an ILGPU Device implementation for the WebAssembly backend.
    /// Always available in Blazor WASM environments.
    /// </summary>
    [DeviceType(AcceleratorType.Wasm)]
    public sealed class WasmILGPUDevice : Device
    {
        #region Static

        /// <summary>
        /// Detects Wasm devices and adds them to the registry. In a browser page without
        /// SharedArrayBuffer (<see cref="IsSupported"/> false) it registers none, so the backend
        /// selection skips Wasm there as it skips WebGPU without an adapter.
        /// </summary>
        public static void GetDevices(
            Predicate<WasmILGPUDevice> predicate,
            DeviceRegistry registry)
        {
            if (predicate is null) throw new ArgumentNullException(nameof(predicate));
            if (registry is null) throw new ArgumentNullException(nameof(registry));
            if (!IsSupported) return;
            var device = new WasmILGPUDevice();
            registry.Register(device, predicate);
        }

        /// <summary>
        /// Whether the Wasm backend can run here. It runs kernels on a pool of workers sharing one
        /// <c>WebAssembly.Memory</c>, which needs <c>SharedArrayBuffer</c>, and browsers expose that only to a
        /// cross-origin isolated page. False in such a browser page without it (for example a host without
        /// the COOP / COEP headers, or a page where a cross-origin-isolation service worker did not take
        /// effect, as on an iPad in BrowserStack, 2026-12-15), and false in a browser without WebAssembly SIMD
        /// (<see cref="WasmBackend.RuntimeSupportsWasmSimd"/>); always true outside a browser.
        /// </summary>
        public static bool IsSupported => UnsupportedReason == null;

        /// <summary>
        /// Why the Wasm backend cannot run in this page (see <see cref="IsSupported"/>), or null when it can.
        /// </summary>
        public static string? UnsupportedReason => _unsupportedReason.Value;

        private static readonly Lazy<string?> _unsupportedReason = new(DetectUnsupportedReason);

        private static string? DetectUnsupportedReason()
        {
            if (!OperatingSystem.IsBrowser()) return null;
            try
            {
                var js = SpawnJSRuntime.Instance;
                if (!WasmBackend.RuntimeSupportsWasmSimd)
                    return "The Wasm backend needs WebAssembly SIMD (128-bit), which this browser does not have; WebGPU, WebGL and the CPU accelerator do not need it.";
                if (!WebGL.WebGLDevice.HasWorkers)
                    return "The Wasm backend runs on workers, and this scope cannot start one (a shared worker in Chrome and Safari cannot).";
                if (js.TypeOf("SharedArrayBuffer") == "function") return null;
                string isolated = js.TypeOf("crossOriginIsolated") == "boolean" ? (js.Get<bool>("crossOriginIsolated") ? "true" : "false") : "not reported";
                return "The Wasm backend needs SharedArrayBuffer, which this page does not have (crossOriginIsolated: " + isolated + "). "
                    + "Serve the page with the headers Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp "
                    + "(or credentialless), or register a cross-origin-isolation service worker; WebGPU, WebGL and the CPU accelerator do not need it.";
            }
            catch (Exception e)
            {
                return "The Wasm backend could not check for WebAssembly SIMD and SharedArrayBuffer: " + e.Message;
            }
        }

        #endregion

        #region Instance

        /// <summary>
        /// The number of hardware threads reported by the browser.
        /// </summary>
        public int HardwareConcurrency { get; }

        /// <summary>
        /// Reads <c>navigator.hardwareConcurrency</c> from the browser. Returns 4 when it is not
        /// reported or cannot be read (for example on desktop, where there is no JS runtime).
        /// </summary>
        /// <returns>The number of logical processors, or 4.</returns>
        public static int GetHardwareConcurrency()
        {
            try
            {
                using var navigator = SpawnJSRuntime.Instance.Get<Navigator>("navigator");
                return navigator.HardwareConcurrency ?? 4;
            }
            catch
            {
                return 4;
            }
        }

        /// <summary>
        /// Creates the Wasm device description: warp size <see cref="WasmBackend.WasmWarpSize"/>,
        /// up to 256 threads per group (<c>MaxGroupSize</c> = (256, 1, 1)), one multiprocessor per
        /// <see cref="HardwareConcurrency"/>, 64 KiB shared memory per group, and a 2 GiB reported
        /// memory size.
        /// </summary>
        public WasmILGPUDevice()
        {
            HardwareConcurrency = GetHardwareConcurrency();
            Name = $"WebAssembly Compute ({HardwareConcurrency} cores)";
            WarpSize = WasmBackend.WasmWarpSize; // emulated warp (shared-mem shuffle); mirrors CPU's 8
            // 256 threads/group enables single-group for most algorithm kernels
            // (RadixSort up to 256 elements, DualScan, etc.) while keeping the
            // fiber dispatch overhead manageable (threads run sequentially per phase).
            MaxGroupSize = new Index3D(256, 1, 1);
            MaxNumThreadsPerGroup = 256;
            NumMultiprocessors = HardwareConcurrency;
            MaxNumThreadsPerMultiprocessor = 256;
            MaxGridSize = new Index3D(int.MaxValue, 1, 1);
            MemorySize = 2L * 1024 * 1024 * 1024;
            // A buffer is one SharedArrayBuffer of int length (WasmMemoryBuffer); the accelerator lowers this to its linear memory.
            MaxBufferLengthInBytes = int.MaxValue;
            MaxSharedMemoryPerGroup = 65536;
            MaxConstantMemory = 65536;
            Capabilities = new WasmCapabilityContext();
        }

        #endregion

        #region Methods

        /// <summary>
        /// Always throws: the Wasm accelerator must be created asynchronously. Use
        /// <see cref="CreateAcceleratorAsync(Context)"/>.
        /// </summary>
        /// <param name="context">The ILGPU context.</param>
        /// <returns>Never returns.</returns>
        /// <exception cref="NotSupportedException">Always.</exception>
        public override Accelerator CreateAccelerator(Context context)
        {
            // Wasm accelerator requires async creation (Worker init, module compilation).
            // Blocking here deadlocks Blazor WASM's single-threaded scheduler.
            throw new NotSupportedException(
                "Wasm accelerator requires async creation. Use CreateAcceleratorAsync() instead.");
        }

        /// <summary>
        /// Creates a <see cref="WasmAccelerator"/> with default <see cref="WasmBackendOptions"/>.
        /// </summary>
        /// <param name="context">The ILGPU context.</param>
        /// <returns>The new accelerator.</returns>
        public override async Task<Accelerator> CreateAcceleratorAsync(Context context)
        {
            return await WasmAccelerator.Create(context);
        }

        /// <summary>
        /// Creates a <see cref="WasmAccelerator"/> with the given backend options.
        /// </summary>
        /// <param name="context">The ILGPU context.</param>
        /// <param name="options">Backend options; default options are used when null.</param>
        /// <returns>The new accelerator.</returns>
        public async Task<WasmAccelerator> CreateAcceleratorAsync(Context context, WasmBackendOptions? options)
        {
            return await WasmAccelerator.Create(context, options ?? new WasmBackendOptions());
        }

        #endregion
    }
}
