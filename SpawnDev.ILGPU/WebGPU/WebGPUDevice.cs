// ---------------------------------------------------------------------------------------
//                               SpawnDev.ILGPU.WebGPU
//                 WebGPU Compute Library for Blazor WebAssembly
//
// File: WebGPUDevice.cs
// ---------------------------------------------------------------------------------------

using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;
using System.Collections.Immutable;

namespace SpawnDev.ILGPU.WebGPU
{
    /// <summary>
    /// Represents a WebGPU device available in the browser.
    /// </summary>
    public sealed class WebGPUDevice : IDisposable
    {
        #region Static

        /// <summary>
        /// Checks if WebGPU is supported in the current browser.
        /// </summary>
        public static bool IsSupported
        {
            get
            {
                try
                {
                    // Both wrappers hold JS slots and must be released; this property is polled
                    // on every accelerator-capability check.
                    using var navigator = SpawnJSRuntime.Instance.Get<Navigator>("navigator");
                    using var gpu = navigator.Gpu;
                    return gpu != null;
                }
                catch
                {
                    return false;
                }
            }
        }

        /// <summary>
        /// Asynchronously detects all available WebGPU devices.
        /// </summary>
        public static async Task<ImmutableArray<WebGPUDevice>> GetDevicesAsync()
        {
            var devices = ImmutableArray.CreateBuilder<WebGPUDevice>();

            if (!IsSupported)
                return devices.ToImmutable();

            try
            {
                using var navigator = SpawnJSRuntime.Instance.Get<Navigator>("navigator");
                using var gpu = navigator.Gpu;

                if (gpu == null)
                    return devices.ToImmutable();

                // Request the default adapter
                var adapter = await gpu.RequestAdapter();

                // Try requesting a high-performance adapter
                var highPerfOptions = new GPURequestAdapterOptions
                {
                    PowerPreference = "high-performance"
                };
                var highPerfAdapter = await gpu.RequestAdapter(highPerfOptions);

                // Each .Info access returns a NEW GPUAdapterInfo wrapper holding its own JS slot,
                // so the two comparisons below must own and release them rather than read .Info inline.
                var adoptedHighPerf = false;
                using (var highPerfInfo = highPerfAdapter?.Info)
                using (var baseInfo = adapter?.Info)
                {
                    // Compare every identifying field, not just .Device - Chrome leaves .Device empty, which
                    // made two different GPUs compare equal ("" == "").
                    // A null default adapter with a non-null high-performance one keeps the high-performance one
                    // rather than enumerating nothing.
                    adoptedHighPerf = highPerfAdapter != null &&
                        (adapter == null ||
                        (highPerfInfo?.Vendor, highPerfInfo?.Architecture, highPerfInfo?.Device, highPerfInfo?.Description)
                            != (baseInfo?.Vendor, baseInfo?.Architecture, baseInfo?.Device, baseInfo?.Description));
                }

                // A distinct high-performance adapter goes FIRST, so devices[0] - what callers and
                // CreatePreferredAcceleratorAsync pick - is the discrete GPU on a hybrid machine.
                // ⚠️ Chrome on Windows currently ignores powerPreference and runs every page on ONE
                // adapter (crbug.com/369219127; MEASURED 2026-10-01 on an Intel HD 620 + NVIDIA 940MX
                // laptop: both requests returned the Intel), so this only takes effect in browsers that
                // honor it. The user-side switch there is Windows Graphics settings or Chrome's
                // --force_high_performance_gpu launch flag.
                if (adoptedHighPerf) devices.Add(new WebGPUDevice(highPerfAdapter!, devices.Count, "high-performance"));
                if (adapter != null) devices.Add(new WebGPUDevice(adapter, devices.Count));

                // On a single-GPU machine the high-performance request resolves to the SAME physical
                // device, so we don't adopt it - but it is still a second GPUAdapter handle that
                // nothing else owns. Release it, or every enumeration leaks one.
                if (!adoptedHighPerf) highPerfAdapter?.Dispose();
            }
            catch (Exception)
            {
                // WebGPU not available or error occurred
            }

            return devices.ToImmutable();
        }

        /// <summary>
        /// Gets the first available WebGPU device.
        /// </summary>
        public static async Task<WebGPUDevice?> GetDefaultDeviceAsync()
        {
            var devices = await GetDevicesAsync();
            return devices.Length > 0 ? devices[0] : null;
        }

        #endregion

        #region Instance

        private static T ReadLimit<T>(GPUAdapter adapter, Func<GPUSupportedLimits, T> reader, T fallback)
        {
            try
            {
                using var limits = adapter.Limits;
                if (limits != null) return reader(limits);
            }
            catch { }
            return fallback;
        }

        private readonly GPUAdapter _adapter;
        private readonly int _deviceIndex;
        private bool _disposed;

        /// <summary>
        /// Constructs a new WebGPU device.
        /// </summary>
        /// <summary>
        /// WebGPU feature names that we recognize and will request if available.
        /// </summary>
        private static readonly string[] KnownFeatures = new[]
        {
            "shader-f16",
            "subgroups",
            "timestamp-query",
            "float32-filterable",
            "float32-blendable",
            "bgra8unorm-storage",
            "rg11b10ufloat-renderable",
            "texture-compression-bc",
            "texture-compression-etc2",
            "texture-compression-astc",
            "indirect-first-instance",
            "depth-clip-control",
            "depth32float-stencil8",
            "clip-distances",
            "dual-source-blending",
        };

        internal WebGPUDevice(GPUAdapter adapter, int deviceIndex, string? powerPreference = null)
        {
            _adapter = adapter ?? throw new ArgumentNullException(nameof(adapter));
            _powerPreference = powerPreference;
            _deviceIndex = deviceIndex;

            // Get adapter info safely.
            // ⚠️ `info.device` IS EMPTY IN CHROME by default - it is the most identifying field and the spec
            // lets a browser withhold it. Taking it verbatim made every log line read `accelerator:  (WebGPU)`,
            // which is worse than useless: it looks like a failed lookup, and it cannot distinguish a
            // discrete GPU from a fallback adapter - the one thing anyone reads this name to find out
            // (MEASURED 2026-09-03: a browser lane suspected of running on the wrong adapter could not be
            // cleared or convicted from its own logs). Vendor and architecture ARE populated, so fall back
            // to them and say plainly when the adapter is a software fallback.
            try
            {
                using var info = adapter.Info;
                Vendor = string.IsNullOrWhiteSpace(info?.Vendor) ? "Unknown" : info!.Vendor;
                Architecture = string.IsNullOrWhiteSpace(info?.Architecture) ? "Unknown" : info!.Architecture;
                Name = !string.IsNullOrWhiteSpace(info?.Device) ? info!.Device
                     : Vendor != "Unknown" || Architecture != "Unknown" ? $"{Vendor} {Architecture}".Trim()
                     : "WebGPU Device";
                // The subgroup width range (Chrome 134+, Dawn). Mesa llvmpipe 8 / 8, an RTX 4070 on D3D12 32 / 32
                // (measured 2026-11-27); 0 when the browser does not report it.
                try { SubgroupMinSize = info?.SubgroupMinSize ?? 0; SubgroupMaxSize = info?.SubgroupMaxSize ?? 0; }
                catch { SubgroupMinSize = 0; SubgroupMaxSize = 0; }
            }
            catch
            {
                Name = "WebGPU Device";
                Vendor = "Unknown";
                Architecture = "Unknown";
            }

            try
            {
                IsFallbackAdapter = adapter.IsFallbackAdapter;
            }
            catch
            {
                IsFallbackAdapter = false;
            }
            // Carried IN THE NAME, because the name is what gets logged. A software fallback adapter is the
            // difference between a benchmark worth quoting and one that is meaningless, and nothing else in
            // a typical log line reveals it.
            if (IsFallbackAdapter) Name = $"{Name} (fallback/software)";

            // Detect supported features from the adapter
            SupportedFeatures = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            try
            {
                using var features = adapter.Features;
                foreach (var featureName in KnownFeatures)
                {
                    if (features.Has(featureName))
                    {
                        SupportedFeatures.Add(featureName);
                    }
                }
            }
            catch
            {
                // Features detection failed — leave empty set
            }

            // Read limits individually so a single property failure doesn't reset all limits.
            // Some WebGPU limits (e.g. maxBufferSize) are unsigned long long in the spec and
            // may overflow int32 on certain adapters.
            MaxComputeWorkgroupSizeX = ReadLimit(adapter, l => (int)(l.MaxComputeWorkgroupSizeX ?? 256), 256);
            MaxComputeWorkgroupSizeY = ReadLimit(adapter, l => (int)(l.MaxComputeWorkgroupSizeY ?? 256), 256);
            MaxComputeWorkgroupSizeZ = ReadLimit(adapter, l => (int)(l.MaxComputeWorkgroupSizeZ ?? 64), 64);
            MaxComputeInvocationsPerWorkgroup = ReadLimit(adapter, l => (int)(l.MaxComputeInvocationsPerWorkgroup ?? 256), 256);
            MaxComputeWorkgroupsPerDimension = ReadLimit(adapter, l => (int)(l.MaxComputeWorkgroupsPerDimension ?? 65535), 65535);
            MaxComputeWorkgroupStorageSize = ReadLimit(adapter, l => (int)(l.MaxComputeWorkgroupStorageSize ?? 16384), 16384);
            MaxBufferSize = ReadLimit(adapter, l => l.MaxBufferSize ?? 268435456L, 268435456L);
            MaxStorageBufferBindingSize = ReadLimit(adapter, l => l.MaxStorageBufferBindingSize ?? 134217728L, 134217728L);
            if (Backend.WebGPUBackend.VerboseLogging) Backend.WebGPUBackend.Log($"[WebGPUDevice] Limits: Invocations={MaxComputeInvocationsPerWorkgroup}, WorkgroupSizeX={MaxComputeWorkgroupSizeX}, SharedMem={MaxComputeWorkgroupStorageSize}, MaxBuf={MaxBufferSize}, MaxBufType={typeof(GPUSupportedLimits).GetProperty("MaxBufferSize")?.PropertyType.Name ?? "?"}");
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the native WebGPU adapter.
        /// </summary>
        public GPUAdapter Adapter => _adapter;

        private readonly string? _powerPreference;
        private bool _adapterTaken;

        /// <summary>
        /// The adapter to create a <c>GPUDevice</c> from. A <c>GPUAdapter</c> can create ONE device: after
        /// <c>requestDevice</c> it is "consumed" and another <c>requestDevice</c> rejects. The first call returns
        /// the enumerated <see cref="Adapter"/> (still owned by this object); later calls request a fresh adapter
        /// with the same power preference, which the caller owns and must dispose once its device exists.
        /// Throws if the browser now returns a different GPU (re-enumerate with a new <c>Context</c> then).
        /// </summary>
        internal async Task<(GPUAdapter Adapter, bool CallerOwns)> TakeAdapterForDeviceAsync()
        {
            if (!_adapterTaken)
            {
                _adapterTaken = true;
                return (_adapter, false);
            }
            using var navigator = SpawnJSRuntime.Instance.Get<Navigator>("navigator");
            using var gpu = navigator.Gpu
                ?? throw new InvalidOperationException("WebGPU is no longer available in this browser.");
            var fresh = _powerPreference == null
                ? await gpu.RequestAdapter()
                : await gpu.RequestAdapter(new GPURequestAdapterOptions { PowerPreference = _powerPreference });
            if (fresh == null)
                throw new InvalidOperationException($"requestAdapter returned null while creating another accelerator on '{Name}'.");
            string vendor = "Unknown", architecture = "Unknown";
            bool isFallback = false;
            try
            {
                using var info = fresh.Info;
                if (!string.IsNullOrWhiteSpace(info?.Vendor)) vendor = info!.Vendor;
                if (!string.IsNullOrWhiteSpace(info?.Architecture)) architecture = info!.Architecture;
                isFallback = fresh.IsFallbackAdapter;
            }
            catch { }
            if (vendor != Vendor || architecture != Architecture || isFallback != IsFallbackAdapter)
            {
                fresh.Dispose();
                throw new InvalidOperationException(
                    $"The browser now returns a different WebGPU adapter ({vendor} {architecture}) than the one this device was " +
                    $"enumerated with ({Vendor} {Architecture}). Create a new Context to re-enumerate the devices.");
            }
            return (fresh, true);
        }

        /// <summary>
        /// Returns the device name.
        /// </summary>
        public string Name { get; }

        /// <summary>
        /// Returns the adapter vendor name.
        /// </summary>
        public string Vendor { get; }

        /// <summary>
        /// Returns the adapter architecture.
        /// </summary>
        public string Architecture { get; }

        /// <summary>
        /// Returns whether this is a fallback (software) adapter.
        /// </summary>
        public bool IsFallbackAdapter { get; }

        /// <summary>The smallest subgroup (warp) width the adapter may run (<c>GPUAdapterInfo.subgroupMinSize</c>); 0 when not reported.</summary>
        public int SubgroupMinSize { get; }

        /// <summary>The largest subgroup (warp) width the adapter may run (<c>GPUAdapterInfo.subgroupMaxSize</c>); 0 when not reported.</summary>
        public int SubgroupMaxSize { get; }

        /// <summary>
        /// Gets the maximum workgroup size in X dimension.
        /// </summary>
        public int MaxComputeWorkgroupSizeX { get; }

        /// <summary>
        /// Gets the maximum workgroup size in Y dimension.
        /// </summary>
        public int MaxComputeWorkgroupSizeY { get; }

        /// <summary>
        /// Gets the maximum workgroup size in Z dimension.
        /// </summary>
        public int MaxComputeWorkgroupSizeZ { get; }

        /// <summary>
        /// Gets the maximum compute invocations per workgroup.
        /// </summary>
        public int MaxComputeInvocationsPerWorkgroup { get; }

        /// <summary>
        /// Gets the maximum dispatch dimensions.
        /// </summary>
        public int MaxComputeWorkgroupsPerDimension { get; }

        /// <summary>
        /// Gets the maximum workgroup storage size in bytes.
        /// </summary>
        public int MaxComputeWorkgroupStorageSize { get; }

        /// <summary>
        /// Gets the maximum buffer size in bytes.
        /// </summary>
        public long MaxBufferSize { get; }

        /// <summary>
        /// Gets the adapter's maximum storage buffer binding size in bytes (<c>maxStorageBufferBindingSize</c>): the
        /// largest range of a buffer one kernel parameter can bind.
        /// </summary>
        public long MaxStorageBufferBindingSize { get; }

        /// <summary>
        /// Gets the set of WebGPU features supported by this adapter.
        /// </summary>
        public HashSet<string> SupportedFeatures { get; }

        /// <summary>Returns true if the adapter supports the shader-f16 feature (native f16 in WGSL).</summary>
        public bool SupportsShaderF16 => SupportedFeatures.Contains("shader-f16");

        /// <summary>Returns true if the adapter supports subgroups (subgroupBroadcast, subgroupShuffle, etc.).</summary>
        public bool SupportsSubgroups => SupportedFeatures.Contains("subgroups");

        /// <summary>Returns true if the adapter supports timestamp queries for GPU profiling.</summary>
        public bool SupportsTimestampQuery => SupportedFeatures.Contains("timestamp-query");

        #endregion

        #region Methods

        /// <summary>
        /// Creates a new WebGPU accelerator from this device.
        /// </summary>
        public async Task<WebGPUNativeAccelerator> CreateAcceleratorAsync()
        {
            return await WebGPUNativeAccelerator.CreateAsync(this);
        }

        /// <summary>
        /// Prints device information to the console.
        /// </summary>
        public void PrintInfo(TextWriter writer)
        {
            writer.WriteLine($"WebGPU Device: {Name}");
            writer.WriteLine($"  Vendor:       {Vendor}");
            writer.WriteLine($"  Architecture: {Architecture}");
            writer.WriteLine($"  Fallback:     {IsFallbackAdapter}");
            writer.WriteLine($"  Max Workgroup Size: ({MaxComputeWorkgroupSizeX}, {MaxComputeWorkgroupSizeY}, {MaxComputeWorkgroupSizeZ})");
            writer.WriteLine($"  Max Invocations:    {MaxComputeInvocationsPerWorkgroup}");
            writer.WriteLine($"  Max Workgroups:     {MaxComputeWorkgroupsPerDimension}");
            writer.WriteLine($"  Max Shared Memory:  {MaxComputeWorkgroupStorageSize} bytes");
            writer.WriteLine($"  Max Buffer Size:    {MaxBufferSize / (1024 * 1024)} MB");
            writer.WriteLine($"  Features ({SupportedFeatures.Count}): {(SupportedFeatures.Count > 0 ? string.Join(", ", SupportedFeatures) : "none")}");
        }

        /// <inheritdoc/>
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _adapter?.Dispose();
        }

        #endregion
    }
}
