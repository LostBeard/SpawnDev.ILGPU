// ---------------------------------------------------------------------------------------
//                               SpawnDev.ILGPU.WebGPU
//                 WebGPU Compute Library for Blazor WebAssembly
//
// File: WebGPUILGPUDevice.cs
// ---------------------------------------------------------------------------------------

using global::ILGPU;
using global::ILGPU.Runtime;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.ILGPU.WebGPU.Backend;

namespace SpawnDev.ILGPU.WebGPU
{
    /// <summary>
    /// Represents an ILGPU Device implementation for WebGPU.
    /// </summary>
    [DeviceType(WebGPUILGPUDevice.WebGPUAcceleratorType)]
    public sealed class WebGPUILGPUDevice : Device, IDisposable
    {
        /// <summary>
        /// The accelerator type constant for WebGPU devices.
        /// </summary>
        public const AcceleratorType WebGPUAcceleratorType = AcceleratorType.WebGPU;
        #region Static

        /// <summary>
        /// Asynchronously detects all available WebGPU devices and registers them.
        /// </summary>
        public static async Task<DeviceRegistry> GetDevicesAsync()
        {
            var registry = new DeviceRegistry();
            await GetDevicesAsync(device => true, registry);
            return registry;
        }

        /// <summary>
        /// Asynchronously detects WebGPU devices matching the predicate.
        /// </summary>
        public static async Task GetDevicesAsync(
            Predicate<WebGPUILGPUDevice> predicate,
            DeviceRegistry registry)
        {
            if (predicate is null)
                throw new ArgumentNullException(nameof(predicate));
            if (registry is null)
                throw new ArgumentNullException(nameof(registry));

            var webGpuDevices = await WebGPUDevice.GetDevicesAsync();
            for (int i = 0; i < webGpuDevices.Length; i++)
            {
                var device = new WebGPUILGPUDevice(webGpuDevices[i], i);
                registry.Register(device, predicate);
            }
        }

        #endregion

        #region Instance

        private readonly WebGPUDevice nativeDevice;

        /// <summary>The smallest subgroup width the adapter may run (<c>GPUAdapterInfo.subgroupMinSize</c>); 0 when not reported.</summary>
        public int SubgroupMinSize { get; }

        /// <summary>The largest subgroup width the adapter may run (<c>GPUAdapterInfo.subgroupMaxSize</c>); 0 when not reported.</summary>
        public int SubgroupMaxSize { get; }

        /// <summary>
        /// True when every subgroup on this adapter has the same width (<see cref="SubgroupMinSize"/> ==
        /// <see cref="SubgroupMaxSize"/>), so <see cref="Device.WarpSize"/> is the width a kernel's <c>Warp.WarpSize</c>
        /// (WGSL <c>subgroup_size</c>) reads. False when the browser does not report the range.
        /// </summary>
        public bool HasFixedSubgroupSize => SubgroupMinSize > 0 && SubgroupMinSize == SubgroupMaxSize;

        /// <summary>
        /// The warp size an adapter's subgroup range gives: 32 clamped into [min, max], so a fixed-width adapter gets its
        /// width. It was 32 whatever the adapter: Mesa's llvmpipe runs 8-wide subgroups, so a kernel's <c>Warp.WarpSize</c>
        /// (the runtime <c>subgroup_size</c>) was 8 while the accelerator said 32, and a rotate-by-one shuffle checked at
        /// width 32 came out wrong (WarpShuffle_CapabilityMatchesWhatTheBackendRuns, Node WebGPU CI on llvmpipe,
        /// 2026-11-27). 32 when the range is not reported.
        /// </summary>
        internal static int WarpSizeFor(int min, int max) =>
            min > 0 && max >= min ? Math.Clamp(32, min, max) : 32;

        /// <summary>
        /// Constructs a new WebGPU ILGPU device.
        /// </summary>
        public WebGPUILGPUDevice(WebGPUDevice device, int deviceIndex)
        {
            nativeDevice = device ?? throw new ArgumentNullException(nameof(device));

            // Set device properties from native WebGPU device
            Name = device.Name;
            SubgroupMinSize = device.SubgroupMinSize;
            SubgroupMaxSize = device.SubgroupMaxSize;
            WarpSize = WarpSizeFor(SubgroupMinSize, SubgroupMaxSize);

            // Map WebGPU workgroup limits to ILGPU concepts
            MaxGroupSize = new Index3D(
                device.MaxComputeWorkgroupSizeX,
                device.MaxComputeWorkgroupSizeY,
                device.MaxComputeWorkgroupSizeZ);

            MaxNumThreadsPerGroup = device.MaxComputeInvocationsPerWorkgroup;

            // WebGPU doesn't expose multiprocessor count directly
            // Use a reasonable estimate based on workgroup capacity
            NumMultiprocessors = 16; // Conservative estimate
            MaxNumThreadsPerMultiprocessor = device.MaxComputeInvocationsPerWorkgroup;

            // Grid size (dispatch) limits
            MaxGridSize = new Index3D(
                device.MaxComputeWorkgroupsPerDimension,
                device.MaxComputeWorkgroupsPerDimension,
                device.MaxComputeWorkgroupsPerDimension);

            // Memory limits
            MemorySize = device.MaxBufferSize;
            // WebGPU exposes no device memory size: MemorySize above is the adapter's maxBufferSize. The largest buffer a kernel can
            // use must also fit one storage binding. The accelerator replaces this with the limits its GPUDevice was granted.
            MaxBufferLengthInBytes = WebGPUNativeAccelerator.MaxBindableBufferBytes(device.MaxBufferSize, device.MaxStorageBufferBindingSize);
            MaxSharedMemoryPerGroup = device.MaxComputeWorkgroupStorageSize;
            MaxConstantMemory = 65536; // WebGPU uniform buffer limit

            CapGroupSizeForSharedMemory();

            // Create basic capability context
            Capabilities = new WebGPUCapabilityContext();
        }

        /// <summary>
        /// Constructs a WebGPU ILGPU device from an externally-provided GPUDevice.
        /// This is used when sharing a device with another library (e.g., ONNX Runtime Web)
        /// that has already created its own GPUDevice. Skips adapter/device probing.
        /// </summary>
        /// <param name="externalDevice">An existing GPUDevice (e.g., from ort.env.webgpu.device).</param>
        public WebGPUILGPUDevice(GPUDevice externalDevice)
        {
            ExternalGPUDevice = externalDevice ?? throw new ArgumentNullException(nameof(externalDevice));

            // Read device info from the GPUDevice if available
            Name = "WebGPU Device (External)";
            try
            {
                using var info = externalDevice.AdapterInfo;
                SubgroupMinSize = info?.SubgroupMinSize ?? 0;
                SubgroupMaxSize = info?.SubgroupMaxSize ?? 0;
            }
            catch { SubgroupMinSize = 0; SubgroupMaxSize = 0; }
            WarpSize = WarpSizeFor(SubgroupMinSize, SubgroupMaxSize);

            // Read limits from the external device
            int maxWorkgroupSizeX = 256, maxWorkgroupSizeY = 256, maxWorkgroupSizeZ = 64;
            int maxInvocations = 256, maxWorkgroups = 65535, maxSharedMem = 16384;
            long maxBufferSize = 268435456;
            long maxStorageBufferBindingSize = 134217728;

            try
            {
                using var limits = externalDevice.Limits;
                if (limits != null)
                {
                    maxWorkgroupSizeX = (int)(limits.MaxComputeWorkgroupSizeX ?? 256);
                    maxWorkgroupSizeY = (int)(limits.MaxComputeWorkgroupSizeY ?? 256);
                    maxWorkgroupSizeZ = (int)(limits.MaxComputeWorkgroupSizeZ ?? 64);
                    maxInvocations = (int)(limits.MaxComputeInvocationsPerWorkgroup ?? 256);
                    maxWorkgroups = (int)(limits.MaxComputeWorkgroupsPerDimension ?? 65535);
                    maxSharedMem = (int)(limits.MaxComputeWorkgroupStorageSize ?? 16384);
                    maxBufferSize = (long)(limits.MaxBufferSize ?? 268435456);
                    maxStorageBufferBindingSize = limits.MaxStorageBufferBindingSize ?? 134217728;
                }
            }
            catch { }

            MaxGroupSize = new Index3D(maxWorkgroupSizeX, maxWorkgroupSizeY, maxWorkgroupSizeZ);
            MaxNumThreadsPerGroup = maxInvocations;
            NumMultiprocessors = 16;
            MaxNumThreadsPerMultiprocessor = maxInvocations;
            MaxGridSize = new Index3D(maxWorkgroups, maxWorkgroups, maxWorkgroups);
            MemorySize = maxBufferSize;
            MaxBufferLengthInBytes = WebGPUNativeAccelerator.MaxBindableBufferBytes(maxBufferSize, maxStorageBufferBindingSize);
            MaxSharedMemoryPerGroup = maxSharedMem;
            MaxConstantMemory = 65536;

            CapGroupSizeForSharedMemory();

            Capabilities = new WebGPUCapabilityContext();
        }

        /// <summary>
        /// Caps MaxNumThreadsPerGroup to avoid exceeding the device's workgroup storage
        /// limit when kernels use GroupExtensions.ExclusiveScan (which is compiled via
        /// ILGroupExtensions.InclusiveScanImplementation and always allocates a fixed
        /// 2048-element shared memory array). RadixSortKernel1 additionally allocates
        /// groupSize * UnrollFactor (4) elements. The total shared memory must fit within
        /// MaxSharedMemoryPerGroup.
        /// </summary>
        private void CapGroupSizeForSharedMemory()
        {
            const int ScanFixedElements = 2048;
            const int RadixSortUnrollFactor = 4;
            const int ElementSize = sizeof(int); // 4 bytes

            int scanOverheadBytes = ScanFixedElements * ElementSize;
            int availableBytes = MaxSharedMemoryPerGroup - scanOverheadBytes;
            if (availableBytes <= 0)
            {
                MaxNumThreadsPerGroup = 64;
                if (Backend.WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPUILGPUDevice] SharedMem={MaxSharedMemoryPerGroup}B too small, capping group size to {MaxNumThreadsPerGroup}");
                return;
            }

            int maxGroupForSharedMem = availableBytes / (RadixSortUnrollFactor * ElementSize);
            int original = MaxNumThreadsPerGroup;
            if (maxGroupForSharedMem < MaxNumThreadsPerGroup)
            {
                // Round down to nearest power of 2 for clean workgroup sizes
                int capped = 1;
                while (capped * 2 <= maxGroupForSharedMem) capped *= 2;
                MaxNumThreadsPerGroup = Math.Max(64, capped);
            }

            if (Backend.WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPUILGPUDevice] SharedMem={MaxSharedMemoryPerGroup}B, maxGroupForSharedMem={maxGroupForSharedMem}, MaxNumThreadsPerGroup: {original} -> {MaxNumThreadsPerGroup}");
        }

        /// <summary>
        /// An externally-provided GPUDevice, set when this device was created via the
        /// external device constructor. Null for standard adapter-based devices.
        /// </summary>
        internal GPUDevice? ExternalGPUDevice { get; }

        /// <summary>
        /// Gets the native WebGPU device.
        /// </summary>
        public WebGPUDevice NativeDevice => nativeDevice;

        /// <summary>
        /// True when this device's adapter offers <c>shader-f16</c> (native f16 in WGSL). The accelerator requests the
        /// feature whenever the adapter has it, so this is known before an accelerator exists; device selection
        /// (<see cref="AcceleratorRequirements.RequiresFloat16Native"/>) reads it. For a device wrapping an external
        /// <see cref="GPUDevice"/> it is whether that device was created with the feature.
        /// </summary>
        public bool AdapterSupportsShaderF16 => HasAdapterFeature("shader-f16");

        /// <summary>
        /// True when this device's adapter offers <c>subgroups</c> (hardware <c>Warp.*</c> / <c>Group.Broadcast</c>).
        /// Requested by the accelerator whenever the adapter has it, so device selection
        /// (<see cref="AcceleratorRequirements.RequiresSubGroups"/>) reads it before an accelerator exists.
        /// <c>WebGPUBackendOptions.ForceDisableSubgroups</c> is per accelerator and not visible here.
        /// </summary>
        public bool AdapterSupportsSubgroups => HasAdapterFeature("subgroups");

        private bool HasAdapterFeature(string feature)
        {
            if (nativeDevice is not null)
                return nativeDevice.SupportedFeatures.Contains(feature);
            try
            {
                using var features = ExternalGPUDevice?.Features;
                return features?.Has(feature) ?? false;
            }
            catch
            {
                return false;
            }
        }

        #endregion

        #region Methods

        /// <summary>
        /// Creates a new WebGPU accelerator synchronously.
        /// NOTE: This will throw as WebGPU requires async initialization.
        /// Use CreateAcceleratorAsync instead.
        /// </summary>
        public override Accelerator CreateAccelerator(Context context)
        {
            throw new NotSupportedException(
                "WebGPU requires async initialization. Use CreateAcceleratorAsync instead.");
        }

        /// <summary>
        /// Creates a new WebGPU accelerator asynchronously.
        /// </summary>
        public override async Task<Accelerator> CreateAcceleratorAsync(Context context)
        {
            return await CreateAcceleratorAsync(context, null);
        }

        /// <summary>
        /// Creates a new WebGPU accelerator asynchronously with the specified options.
        /// </summary>
        /// <param name="context">The ILGPU context.</param>
        /// <param name="options">The backend configuration options (null for defaults).</param>
        /// <returns>A task that represents the async creation of the WebGPU accelerator.</returns>
        public async Task<WebGPUAccelerator> CreateAcceleratorAsync(Context context, WebGPUBackendOptions? options)
        {
            return await WebGPUAccelerator.CreateAsync(context, this, options);
        }

        #endregion
    
        /// <summary>Releases the underlying browser handle.</summary>
        /// <remarks>
        /// ⚠️ ILGPU's <c>Device</c> is not IDisposable and <c>Context</c> never disposed its registry, so
        /// the <c>WebGPUDevice</c> created during device enumeration - and the JS handle it owns - was
        /// never released. MEASURED 2026-09-02 by dumping SpawnJS's object table from the demo console
        /// mid-run: ~36 live GPUAdapter objects, one per Context created, each holding real GPU driver
        /// resources. The fork's Context.Dispose now disposes every registered device that implements
        /// IDisposable; this is the other half of that fix.
        /// </remarks>
        public void Dispose() => nativeDevice?.Dispose();
}
}
