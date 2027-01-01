// ---------------------------------------------------------------------------------------
//                               SpawnDev.ILGPU.WebGPU
//                 WebGPU Compute Library for Blazor WebAssembly
//
// File: WebGPUNativeAccelerator.cs
// ---------------------------------------------------------------------------------------

using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.ILGPU.WebGPU.Backend;

namespace SpawnDev.ILGPU.WebGPU
{
    /// <summary>
    /// Represents a WebGPU accelerator for GPU compute in the browser.
    /// </summary>
    public sealed class WebGPUNativeAccelerator : IDisposable
    {
        #region Static

        /// <summary>
        /// Creates a WebGPU accelerator asynchronously.
        /// </summary>
        public static async Task<WebGPUNativeAccelerator> CreateAsync(WebGPUDevice device)
        {
            var accelerator = new WebGPUNativeAccelerator(device);
            await accelerator.InitializeAsync();
            return accelerator;
        }

        /// <summary>
        /// Creates a WebGPU accelerator from an externally-provided GPUDevice.
        /// This is used when sharing a device with another library (e.g., ONNX Runtime Web)
        /// that has already created its own GPUDevice. Skips adapter probing and device
        /// creation — uses the provided device directly.
        /// </summary>
        /// <param name="externalDevice">An existing GPUDevice (e.g., from ORT's env.webgpu.device).</param>
        public static WebGPUNativeAccelerator CreateFromExternalDevice(GPUDevice externalDevice)
        {
            if (externalDevice == null)
                throw new ArgumentNullException(nameof(externalDevice));

            var accelerator = new WebGPUNativeAccelerator(externalDevice);
            return accelerator;
        }

        #endregion

        #region Instance

        private static readonly GPUCommandBuffer[] _submitArray = new GPUCommandBuffer[1];
        private GPUDevice? _gpuDevice;
        private GPUQueue? _queue;
        private bool _isInitialized;
        private bool _disposed;

        // Accumulated GPU validation errors surfaced via ThrowIfGpuErrors()
        private readonly List<string> _pendingGpuErrors = new();
        private bool _pendingOutOfMemory;       // one of them says that the device had no memory

        // Tracks in-flight CheckShaderAsync tasks. SynchronizeAsync awaits these before
        // calling ThrowIfGpuErrors so a fire-and-forget shader-validation error from THIS
        // dispatch is surfaced HERE, not in the next caller's sync. Without tracking,
        // the test's `await accelerator.SynchronizeAsync()` could return before
        // CheckShaderAsync calls AddShaderError, and the queued error would leak to the
        // next test (rc.13 ILGPUReduceHalfTest seeing a stale 12-binding error from the
        // prior ManyViews_11Views test).
        private readonly List<System.Threading.Tasks.Task> _pendingShaderChecks = new();
        private readonly object _pendingShaderChecksLock = new();

        internal void TrackShaderCheck(System.Threading.Tasks.Task task)
        {
            lock (_pendingShaderChecksLock)
            {
                _pendingShaderChecks.Add(task);
            }
        }

        internal async System.Threading.Tasks.Task DrainShaderChecksAsync()
        {
            System.Threading.Tasks.Task[] snapshot;
            lock (_pendingShaderChecksLock)
            {
                if (_pendingShaderChecks.Count == 0) return;
                snapshot = _pendingShaderChecks.ToArray();
                _pendingShaderChecks.Clear();
            }
            try { await System.Threading.Tasks.Task.WhenAll(snapshot); }
            catch { /* individual task exceptions are surfaced via AddShaderError -> ThrowIfGpuErrors */ }
        }

        /// <summary>
        /// Called by CheckShaderAsync to feed shader compilation errors into the pending
        /// error list. These errors are surfaced as hard failures on the next Synchronize() call.
        /// </summary>
        internal void AddShaderError(string errorMessage)
        {
            _pendingGpuErrors.Add(errorMessage);
        }

        /// <summary>
        /// True once the GPU device has been lost (driver crash, GPU reset, etc.).
        /// All subsequent dispatch and synchronize calls will throw.
        /// </summary>
        public bool IsDeviceLost { get; private set; }

        /// <summary>
        /// Fired when the GPU device is lost. Parameters are (reason, message).
        /// Reason is one of: "destroyed", "unknown".
        /// </summary>
        public event Action<string, string>? DeviceLost;

        // Known-benign error substrings that should be logged but not propagated
        private static readonly string[] _benignErrorSubstrings = new[]
        {
            "powerPreference",
        };

        // Shader cache: key is (WGSL source, override-constants signature), value is compiled shader.
        // The composite key avoids allocating a full-WGSL-length string copy per lookup (the old
        // $"{wgsl}\n__CONSTANTS__:..." concat ran on every dispatch).
        // LRU-ordered: _shaderLru holds entries most-recently-used FIRST, the dictionary indexes into it, so
        // both lookup and recency refresh are O(1) and eviction is O(1) off the tail. Only maintained as a
        // list when a cap is set; with MaxCachedShaders == 0 the ordering work still runs but never evicts
        // (a MoveToFirst on a LinkedList is two pointer writes - immaterial next to a dispatch).
        private sealed class ShaderCacheEntry
        {
            public (string Wgsl, string Constants) Key;
            public WebGPUComputeShader Shader = null!;
        }
        private readonly Dictionary<(string Wgsl, string Constants), LinkedListNode<ShaderCacheEntry>> _shaderCache = new();
        private readonly LinkedList<ShaderCacheEntry> _shaderLru = new();

        /// <summary>Number of compiled shaders currently held in this accelerator's shader cache.</summary>
        public int CachedShaderCount => _shaderCache.Count;

        /// <summary>
        /// Raised just BEFORE a cached shader is disposed (LRU eviction or an explicit cache clear), so caches
        /// holding a reference to it can drop that reference first. Without this, the dispatch path's
        /// shader-resolution cache would keep pointing at a disposed shader and hand back a released pipeline
        /// on its next hit. Subscribed by the owning <see cref="WebGPUAccelerator"/>.
        /// </summary>
        internal event Action<WebGPUComputeShader>? ShaderEvicting;

        /// <summary>
        /// Disposes every cached shader (module + pipeline + bind-group layout) and empties the cache,
        /// releasing their GPU resources and interop handles without disposing the accelerator itself.
        /// <see cref="ShaderEvicting"/> fires per shader so dependent caches invalidate in lockstep.
        /// </summary>
        public void ClearShaderCache()
        {
            foreach (var node in _shaderCache.Values)
            {
                ShaderEvicting?.Invoke(node.Value.Shader);
                node.Value.Shader.Dispose();
            }
            _shaderCache.Clear();
            _shaderLru.Clear();
        }

        // Drop least-recently-used entries until the cache is within MaxCachedShaders.
        private void TrimShaderCache()
        {
            var cap = WebGPUBackend.MaxCachedShaders;
            if (cap <= 0) return;
            while (_shaderCache.Count > cap)
            {
                var lru = _shaderLru.Last;
                if (lru == null) break;
                _shaderLru.RemoveLast();
                _shaderCache.Remove(lru.Value.Key);
                ShaderEvicting?.Invoke(lru.Value.Shader);
                lru.Value.Shader.Dispose();
            }
        }

        /// <summary>
        /// Constructs a new WebGPU accelerator from a WebGPUDevice (adapter-based, needs InitializeAsync).
        /// </summary>
        private WebGPUNativeAccelerator(WebGPUDevice device)
        {
            Device = device ?? throw new ArgumentNullException(nameof(device));
        }

        /// <summary>
        /// Constructs a WebGPU accelerator from an existing GPUDevice (external device injection).
        /// The device is already initialized — no adapter probing or device creation needed.
        /// </summary>
        private WebGPUNativeAccelerator(GPUDevice externalDevice)
        {
            _gpuDevice = externalDevice ?? throw new ArgumentNullException(nameof(externalDevice));
            _queue = externalDevice.Queue;
            _isInitialized = true;

            // Read device features
            EnabledFeatures = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            try
            {
                using var features = externalDevice.Features;
                foreach (var featureName in new[] { "shader-f16", "subgroups", "timestamp-query" })
                {
                    // Honor ForceEmulatedF16 even on the external-device path so EnabledFeatures
                    // stays consistent with HasShaderF16.
                    if (featureName == "shader-f16" && Backend.WebGPUBackend.ForceEmulatedF16)
                        continue;
                    if (features.Has(featureName))
                        EnabledFeatures.Add(featureName);
                }
            }
            catch { }
            AddWgslLanguageFeatures(EnabledFeatures);

            // Listen for uncaptured GPU errors
            SubscribeUncapturedError();

            // Monitor device loss (resolves once when the device becomes invalid)
            _ = MonitorDeviceLostAsync();

            MaxBufferLengthInBytes = ReadGrantedMaxBufferBytes(externalDevice);
            MaxStorageBuffersPerShaderStage = ReadGrantedStorageBuffers(externalDevice, 8);

            if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log("[WebGPU] Accelerator created from external GPUDevice (shared with ORT)");
        }

        /// <summary>
        /// Adds the WGSL language features the code generator uses to <paramref name="features"/>, prefixed
        /// <c>wgsl:</c> (<see cref="WebGPUBackend.PackedInt8DotLanguageFeature"/>). They are properties of the
        /// browser's WGSL compiler (<c>navigator.gpu.wgslLanguageFeatures</c>), not of the device, and are absent
        /// on hosts without them (a missing <c>navigator.gpu</c> or set reads as none).
        /// </summary>
        private static void AddWgslLanguageFeatures(HashSet<string> features)
        {
            try
            {
                using var navigator = SpawnDev.SpawnJS.SpawnJSRuntime.Instance.Get<Navigator>("navigator");
                using var gpu = navigator?.Gpu;
                using var languageFeatures = gpu?.WGSLLanguageFeatures;
                if (languageFeatures != null && languageFeatures.Has("packed_4x8_integer_dot_product"))
                    features.Add(WebGPUBackend.PackedInt8DotLanguageFeature);
            }
            catch { }
        }

        /// <summary>
        /// Initializes the accelerator by requesting the GPU device with detected features.
        /// </summary>
        private async Task InitializeAsync()
        {
            if (_isInitialized)
                return;

            // A GPUAdapter can create ONE device. The first accelerator on this WebGPUDevice uses the enumerated
            // adapter; later ones get a fresh adapter for the same GPU, released when this method returns (the
            // GPUDevice keeps what it needs). Before 2026-10-13 a second accelerator re-used the consumed adapter
            // and every requestDevice below threw "adapter is consumed".
            var (adapter, ownsAdapter) = await Device.TakeAdapterForDeviceAsync();
            using var freshAdapterLease = ownsAdapter ? adapter : null;
            var requestedFeatures = Device.SupportedFeatures.ToList();
            // Test-only: when ForceEmulatedF16 is set, never request shader-f16 from the
            // adapter even if it supports it. This drops the device onto the emulation
            // codegen path for test verification.
            if (Backend.WebGPUBackend.ForceEmulatedF16)
                requestedFeatures.Remove("shader-f16");

            // Query the adapter's actual limits so we can request the maximum supported.
            // WebGPU defaults are conservative (e.g. 256 for workgroup size, 8 for storage buffers).
            // ILGPU reads adapter limits to determine kernel compilation parameters like workgroup_size,
            // so we MUST request those same limits when creating the device — otherwise the device
            // falls back to defaults and rejects shaders compiled for the adapter's capabilities.
            int maxStorageBuffers = 10;
            int maxComputeInvocations = 256;
            int maxWorkgroupSizeX = 256;
            int maxWorkgroupSizeY = 256;
            int maxWorkgroupSizeZ = 64;
            int maxWorkgroupStorageSize = 16384;
            long maxBufferSize = 268435456;
            long maxStorageBufferBindingSize = 134217728; // WebGPU spec default: 128 MiB
            try
            {
                using var adapterLimits = adapter.Limits;
                maxStorageBuffers = adapterLimits.MaxStorageBuffersPerShaderStage ?? 10;
                maxComputeInvocations = (int)(adapterLimits.MaxComputeInvocationsPerWorkgroup ?? 256);
                maxWorkgroupSizeX = (int)(adapterLimits.MaxComputeWorkgroupSizeX ?? 256);
                maxWorkgroupSizeY = (int)(adapterLimits.MaxComputeWorkgroupSizeY ?? 256);
                maxWorkgroupSizeZ = (int)(adapterLimits.MaxComputeWorkgroupSizeZ ?? 64);
                maxWorkgroupStorageSize = (int)(adapterLimits.MaxComputeWorkgroupStorageSize ?? 16384);
                maxBufferSize = (long)(adapterLimits.MaxBufferSize ?? 268435456);
                maxStorageBufferBindingSize = adapterLimits.MaxStorageBufferBindingSize ?? 134217728;
            }
            catch
            {
                // Limits query failed — use fallback
            }
            MaxStorageBuffersPerShaderStage = maxStorageBuffers;
            if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPU] Adapter limits: maxStorageBuffers={maxStorageBuffers}, maxComputeInvocations={maxComputeInvocations}, maxWorkgroupSizeX={maxWorkgroupSizeX}, maxWorkgroupStorageSize={maxWorkgroupStorageSize}, maxStorageBufferBindingSize={maxStorageBufferBindingSize}");

            // Use Dictionary for RequiredLimits to ensure reliable JS interop serialization.
            // Anonymous objects may not serialize correctly through BlazorJS's interop layer.
            var requiredLimits = new Dictionary<string, object>
            {
                ["maxStorageBuffersPerShaderStage"] = maxStorageBuffers,
                ["maxComputeInvocationsPerWorkgroup"] = maxComputeInvocations,
                ["maxComputeWorkgroupSizeX"] = maxWorkgroupSizeX,
                ["maxComputeWorkgroupSizeY"] = maxWorkgroupSizeY,
                ["maxComputeWorkgroupSizeZ"] = maxWorkgroupSizeZ,
                ["maxComputeWorkgroupStorageSize"] = maxWorkgroupStorageSize,
                ["maxBufferSize"] = maxBufferSize,
                ["maxStorageBufferBindingSize"] = maxStorageBufferBindingSize,
            };

            // Request device with detected features and the adapter's max storage buffer limit.
            try
            {
                var descriptor = new GPUDeviceDescriptor
                {
                    RequiredFeatures = requestedFeatures.Count > 0 ? requestedFeatures : null,
                    RequiredLimits = requiredLimits
                };
                _gpuDevice = await adapter.RequestDevice(descriptor);
                if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPU] Device created with features + limits (maxStorage={maxStorageBuffers})");
            }
            catch (Exception ex)
            {
                if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPU] Device creation with features failed: {ex.Message}");
                // Fall back: try without features but with limits
                try
                {
                    var descriptor = new GPUDeviceDescriptor
                    {
                        RequiredLimits = requiredLimits
                    };
                    _gpuDevice = await adapter.RequestDevice(descriptor);
                    if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPU] Device created with limits only (maxStorage={maxStorageBuffers})");
                    // Clear features since we couldn't request them
                    requestedFeatures.Clear();
                }
                catch (Exception ex2)
                {
                    if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPU] Device creation with limits failed: {ex2.Message}");
                    // Fall back to fully default device
                    _gpuDevice = await adapter.RequestDevice();
                    if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log("[WebGPU] Device created with defaults (no limits override)");
                    requestedFeatures.Clear();
                }
            }
            if (_gpuDevice == null)
                throw new InvalidOperationException("Failed to request WebGPU device");

            // What the device was GRANTED, not what was asked for: the fallbacks above end on a default device (256 MiB buffers,
            // 128 MiB bindings).
            MaxBufferLengthInBytes = ReadGrantedMaxBufferBytes(_gpuDevice);
            MaxStorageBuffersPerShaderStage = ReadGrantedStorageBuffers(_gpuDevice, maxStorageBuffers);

            // Store actually enabled features
            EnabledFeatures = new HashSet<string>(requestedFeatures, StringComparer.OrdinalIgnoreCase);
            AddWgslLanguageFeatures(EnabledFeatures);

            // Listen for uncaptured GPU errors (e.g., Invalid ComputePipeline, validation errors)
            SubscribeUncapturedError();

            // Monitor device loss (resolves once when the device becomes invalid)
            _ = MonitorDeviceLostAsync();

            _queue = _gpuDevice.Queue;
            _isInitialized = true;
        }

        /// <summary>
        /// Handles uncaptured GPU validation errors.
        /// </summary>
        private void OnGPUUncapturedError(GPUUncapturedErrorEvent e)
        {
            try
            {
                using var error = e.Error;
                var message = error?.Message ?? "Unknown GPU error";
                if (WebGPUBackend.VerboseLogging)
                    WebGPUBackend.Log($"[WebGPU ERROR] {message}");

                if (WebGPUBackend.VerboseLogging && _lastCompiledWGSL != null)
                {
                    WebGPUBackend.Log($"[WebGPU ERROR] WGSL source ({_lastCompiledWGSL.Length} chars):");
                    WebGPUBackend.Log(_lastCompiledWGSL);
                }

                // Capture non-benign errors for propagation via ThrowIfGpuErrors()
                bool isBenign = false;
                foreach (var substr in _benignErrorSubstrings)
                {
                    if (message.Contains(substr, StringComparison.OrdinalIgnoreCase))
                    {
                        isBenign = true;
                        break;
                    }
                }
                if (!isBenign)
                {
                    _pendingGpuErrors.Add(message);
                    _pendingOutOfMemory |= error?.ErrorType == "GPUOutOfMemoryError";
                }
            }
            catch
            {
                // Swallow any exceptions to avoid triggering Blazor's unhandled error banner
            }
        }

        /// <summary>
        /// Monitors the GPU device's lost promise. Resolves once when the device becomes invalid.
        /// Only fires the DeviceLost event for unexpected loss — not when the device is
        /// intentionally destroyed via Dispose().
        /// </summary>
        private async Task MonitorDeviceLostAsync()
        {
            try
            {
                var info = await _gpuDevice!.Lost;
                var reason = info.Reason ?? "unknown";
                var message = info.Message ?? "GPU device lost";

                // Our own Destroy comes after _disposed is set. The reason does not tell it apart: Safari on an iPhone says "destroyed" when it takes the device away for its memory.
                if (_disposed)
                    return;

                IsDeviceLost = true;
                if (WebGPUBackend.VerboseLogging)
                    WebGPUBackend.Log($"[WebGPU] Device lost: reason={reason}, message={message}");
                DeviceLost?.Invoke(reason, message);
            }
            catch
            {
                // Swallow — if the promise fails, we can't monitor device loss
            }
        }

        /// <summary>
        /// Throws an <see cref="InvalidOperationException"/> (a <see cref="WebGPUOutOfMemoryException"/> when the device had no memory for something) if any GPU errors
        /// have been captured since the last call. Clears the error list after throwing.
        /// Called by <see cref="WebGPUAccelerator.SynchronizeInternal"/> to surface GPU
        /// errors to the caller (e.g. test framework) instead of silently swallowing them.
        /// </summary>
        internal void ThrowIfGpuErrors()
        {
            if (IsDeviceLost)
                throw new InvalidOperationException("WebGPU device has been lost and cannot accept commands.");

            // a batch queued behind a pipeline build (WebGPUBackend.DeferPipelineBuilds) fails in the background: its error
            // is kept in JS and surfaces here, where the same failure would otherwise have been thrown from Flush
            if (WebGPUBackend.DeferPipelineBuilds && WebGPUDispatchPlan.DeferAvailable)
            {
                var deferred = SpawnDev.SpawnJS.SpawnJSRuntime.Instance.Call<string>("ilgpuWebGPUPlan.takeDeferredError");
                if (!string.IsNullOrEmpty(deferred)) _pendingGpuErrors.Add("[deferred batch] " + deferred);
            }

            if (_pendingGpuErrors.Count == 0)
                return;

            var errors = new List<string>(_pendingGpuErrors);
            _pendingGpuErrors.Clear();
            bool outOfMemory = _pendingOutOfMemory;
            _pendingOutOfMemory = false;

            var combined = string.Join("\n", errors);
            var message = $"[WebGPU] {errors.Count} GPU error(s) during dispatch:\n{combined}";
            throw outOfMemory ? new WebGPUOutOfMemoryException(message) : new InvalidOperationException(message);
        }

        /// <summary>
        /// The last WGSL source that was compiled, for error debugging.
        /// </summary>
        internal string? _lastCompiledWGSL;

        #endregion

        #region Properties

        /// <summary>
        /// Returns the parent WebGPU device. Null when using an externally-provided GPUDevice.
        /// </summary>
        public WebGPUDevice? Device { get; }

        /// <summary>
        /// Returns the native GPU device.
        /// </summary>
        public GPUDevice? NativeDevice => _gpuDevice;

        /// <summary>
        /// Returns the GPU command queue.
        /// </summary>
        public GPUQueue? Queue => _queue;

        /// <summary>
        /// Returns whether the accelerator is initialized.
        /// </summary>
        public bool IsInitialized => _isInitialized;

        /// <summary>
        /// Gets the set of WebGPU features that were successfully enabled on this device.
        /// </summary>
        public HashSet<string> EnabledFeatures { get; private set; } = new(StringComparer.OrdinalIgnoreCase);

        /// <summary>
        /// Returns true if shader-f16 is enabled on this device AND the test-only
        /// override <see cref="Backend.WebGPUBackend.ForceEmulatedF16"/> is not set.
        /// </summary>
        public bool HasShaderF16 => !Backend.WebGPUBackend.ForceEmulatedF16 && EnabledFeatures.Contains("shader-f16");

        /// <summary>Returns true if subgroups are enabled on this device.</summary>
        public bool HasSubgroups => EnabledFeatures.Contains("subgroups");

        /// <summary>Returns true if timestamp queries are enabled on this device.</summary>
        public bool HasTimestampQuery => EnabledFeatures.Contains("timestamp-query");

        /// <summary>
        /// Maximum number of storage buffer bindings per shader stage.
        /// WebGPU spec default: 8. Chrome typically supports 10.
        /// Kernels with more ArrayView parameters than this limit will fail at pipeline creation.
        /// Use structs to pack related data into fewer bindings.
        /// </summary>
        public int MaxStorageBuffersPerShaderStage { get; private set; } = 10;

        /// <summary>
        /// The largest buffer this device can create AND bind as one storage buffer, in bytes: the smaller of its granted
        /// <c>maxBufferSize</c> and <c>maxStorageBufferBindingSize</c>, rounded down to a multiple of 4 (buffer sizes are
        /// padded to 4). Past it <c>createBuffer</c> or every bind group of the buffer fails with a validation error.
        /// </summary>
        public long MaxBufferLengthInBytes { get; private set; } = MaxBindableBufferBytes(268435456, 134217728);

        /// <summary>The smaller of the two limits, rounded down to a multiple of 4.</summary>
        internal static long MaxBindableBufferBytes(long maxBufferSize, long maxStorageBufferBindingSize) =>
            Math.Min(maxBufferSize, maxStorageBufferBindingSize) & ~3L;

        /// <summary>Reads <see cref="MaxBindableBufferBytes"/> from a device's granted limits (spec defaults when unreadable).</summary>
        private static long ReadGrantedMaxBufferBytes(GPUDevice device)
        {
            long maxBufferSize = 268435456, maxStorageBufferBindingSize = 134217728;
            try
            {
                using var limits = device.Limits;
                if (limits != null)
                {
                    maxBufferSize = limits.MaxBufferSize ?? maxBufferSize;
                    maxStorageBufferBindingSize = limits.MaxStorageBufferBindingSize ?? maxStorageBufferBindingSize;
                }
            }
            catch { /* the spec defaults: every device has at least these */ }
            return MaxBindableBufferBytes(maxBufferSize, maxStorageBufferBindingSize);
        }

        // A default device (the last fallback) grants 8, the least WebGPU promises, whatever the adapter has.
        private static int ReadGrantedStorageBuffers(GPUDevice device, int asked)
        {
            try { using var limits = device.Limits; return limits.MaxStorageBuffersPerShaderStage ?? asked; }
            catch { return asked; }      // the limits cannot be read: as before
        }

        /// <summary>
        /// Optional callback to flush pending batched ILGPU kernel dispatches.
        /// Set by WebGPUAccelerator so WebGPUBuffer auto-flushes before a readback (kernel results
        /// must be submitted before they are copied out) AND before a host write (a kernel launched
        /// before the write must be submitted before queue.writeBuffer overwrites its input).
        /// </summary>
        internal Action? FlushPendingCommands { get; set; }

        #endregion

        #region Buffer Methods

        /// <summary>
        /// Allocates a GPU buffer with the specified size.
        /// </summary>
        public WebGPUBuffer<T> Allocate<T>(long length) where T : unmanaged
        {
            EnsureInitialized();
            return new WebGPUBuffer<T>(this, length);
        }

        /// <summary>
        /// Allocates a GPU buffer and copies data from an array.
        /// </summary>
        public WebGPUBuffer<T> Allocate<T>(T[] data) where T : unmanaged
        {
            EnsureInitialized();
            var buffer = new WebGPUBuffer<T>(this, data.Length);
            buffer.CopyFromHost(data);
            return buffer;
        }

        #endregion

        #region Compute Methods

        /// <summary>
        /// Creates a compute shader from WGSL source code.
        /// </summary>
        public WebGPUComputeShader CreateComputeShader(
            string wgslSource,
            string entryPoint = "main",
            Dictionary<string, object>? overrideConstants = null,
            string? label = null)
        {
            EnsureInitialized();
            return new WebGPUComputeShader(this, wgslSource, entryPoint, overrideConstants, label);
        }

        /// <summary>
        /// Gets a cached compute shader or creates a new one.
        /// When caching is enabled, shaders are reused across kernel invocations.
        /// Override constants are part of the cache key since they affect pipeline creation.
        /// </summary>
        public WebGPUComputeShader GetOrCreateComputeShader(
            string wgslSource,
            string entryPoint = "main",
            Dictionary<string, object>? overrideConstants = null,
            string? label = null)
            => GetOrCreateComputeShader(wgslSource, entryPoint, overrideConstants, label, deferBuild: false);

        /// <summary>
        /// <see cref="GetOrCreateComputeShader(string, string, Dictionary{string, object}?, string?)"/>; with <paramref name="deferBuild"/>
        /// a NEW shader's pipeline is built in the background (<see cref="Backend.WebGPUBackend.DeferPipelineBuilds"/>).
        /// </summary>
        internal WebGPUComputeShader GetOrCreateComputeShader(
            string wgslSource,
            string entryPoint,
            Dictionary<string, object>? overrideConstants,
            string? label,
            bool deferBuild,
            bool trim = true)   // false in the middle of a launch: an eviction submits the batch that already holds the launch's numbers
        {
            if (!WebGPUBackend.EnableShaderCaching)
                return CreateComputeShader(wgslSource, entryPoint, overrideConstants, label);

            // Build cache key: (WGSL source, sorted override-constants signature). Using a composite
            // key instead of concatenating the constants onto the WGSL avoids allocating a full
            // WGSL-length string copy on every dispatch (constants string is small / "" when none).
            string constantsKey = "";
            if (overrideConstants != null && overrideConstants.Count > 0)
            {
                constantsKey = string.Join(",",
                    overrideConstants.OrderBy(kv => kv.Key).Select(kv => $"{kv.Key}={kv.Value}"));
            }
            var cacheKey = (wgslSource, constantsKey);

            if (_shaderCache.TryGetValue(cacheKey, out var cachedNode))
            {
                if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log("[WebGPU] Using cached shader");
                // Refresh recency so a hot kernel is never the eviction victim.
                if (!ReferenceEquals(_shaderLru.First, cachedNode))
                {
                    _shaderLru.Remove(cachedNode);
                    _shaderLru.AddFirst(cachedNode);
                }
                return cachedNode.Value.Shader;
            }

            if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log("[WebGPU] Creating and caching new shader");
            var shader = deferBuild && constantsKey.Length == 0 && WebGPUDispatchPlan.DeferAvailable
                ? WebGPUComputeShader.CreateDeferred(this, wgslSource, entryPoint, label)
                : CreateComputeShader(wgslSource, entryPoint, overrideConstants, label);
            var node = _shaderLru.AddFirst(new ShaderCacheEntry { Key = cacheKey, Shader = shader });
            _shaderCache[cacheKey] = node;
            if (trim) TrimShaderCache();
            return shader;
        }

        private readonly Dictionary<(string Wgsl, string Constants), Task> _pendingPrecompiles = new();

        /// <summary>
        /// Compile a shader in the background (<c>createComputePipelineAsync</c>) and put it in the shader cache, where
        /// <see cref="GetOrCreateComputeShader"/> finds it at the first dispatch. Several precompiles run in parallel in the browser.
        /// With <see cref="Backend.WebGPUBackend.DeferPipelineBuilds"/> it is in the cache from the start: a dispatch that comes
        /// before the build is done waits for the rest of it, and does not start a second one.
        /// A failure is not reported here: the shader is simply not cached, so the first dispatch compiles it the usual way and
        /// reports the error through the usual path. No-op when shader caching is off or the shader is already cached.
        /// </summary>
        public async Task PrecompileComputeShaderAsync(string wgslSource, string entryPoint = "main", string? label = null)
        {
            if (!WebGPUBackend.EnableShaderCaching) return;
            var cacheKey = (wgslSource, "");
            if (_shaderCache.TryGetValue(cacheKey, out var cached)) { await WhenBuiltAsync(cached.Value, label ?? entryPoint); return; }
            if (WebGPUBackend.DeferPipelineBuilds && WebGPUDispatchPlan.DeferAvailable)
            {
                WebGPUComputeShader ahead;
                try { ahead = WebGPUComputeShader.CreateDeferred(this, wgslSource, entryPoint, label, ahead: true); }
                catch (Exception ex)
                {
                    if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPU] Precompile of '{label ?? entryPoint}' failed (the first dispatch compiles it again): {ex.Message}");
                    return;
                }
                var entry = new ShaderCacheEntry { Key = cacheKey, Shader = ahead };
                _shaderCache[cacheKey] = _shaderLru.AddFirst(entry);
                TrimShaderCache();
                await WhenBuiltAsync(entry, label ?? entryPoint);
                return;
            }
            if (_pendingPrecompiles.TryGetValue(cacheKey, out var pending)) { await pending; return; }
            var create = WebGPUComputeShader.CreateAsync(this, wgslSource, entryPoint, null, label);
            _pendingPrecompiles[cacheKey] = create;
            try
            {
                var shader = await create;
                if (_shaderCache.ContainsKey(cacheKey)) { shader.Dispose(); return; }   // a dispatch compiled it meanwhile
                var node = _shaderLru.AddFirst(new ShaderCacheEntry { Key = cacheKey, Shader = shader });
                _shaderCache[cacheKey] = node;
                TrimShaderCache();
            }
            catch (Exception ex)
            {
                if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPU] Precompile of '{label ?? entryPoint}' failed (the first dispatch compiles it again): {ex.Message}");
            }
            finally { _pendingPrecompiles.Remove(cacheKey); }
        }

        // Waits until the shader's pipeline is built. One that failed leaves the cache: the next dispatch builds it again and reports
        // the error. Dispatches that came in between have built it themselves by then (resolveDeferred) and reported theirs.
        private async Task WhenBuiltAsync(ShaderCacheEntry entry, string label)
        {
            string error;
            try { error = await entry.Shader.WhenBuiltAsync(); }
            catch (Exception ex) { error = ex.Message; }
            if (error.Length == 0) return;
            if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPU] Precompile of '{label}' failed (the first dispatch compiles it again): {error}");
            if (!_shaderCache.TryGetValue(entry.Key, out var node) || !ReferenceEquals(node.Value, entry)) return;   // gone, or built anew
            _shaderCache.Remove(entry.Key);
            _shaderLru.Remove(node);
            ShaderEvicting?.Invoke(entry.Shader);
            entry.Shader.Dispose();
        }

        /// <summary>How many pipelines the browser is building in the background for this device (see <see cref="WebGPUAccelerator.BuildingPipelineCount"/>).</summary>
        internal int BuildingPipelineCount => _gpuDevice is null || !WebGPUDispatchPlan.DeferAvailable
            ? 0
            : SpawnDev.SpawnJS.SpawnJSRuntime.Instance.Call<GPUDevice, int>("ilgpuWebGPUPlan.pipelinesBuilding", _gpuDevice);

        /// <summary>
        /// Runs a compute shader with the specified dispatch size.
        /// </summary>
        public void Dispatch(WebGPUComputeShader shader, uint workgroupCountX, uint workgroupCountY = 1, uint workgroupCountZ = 1)
        {
            EnsureInitialized();

            var encoder = _gpuDevice!.CreateCommandEncoder();
            var passEncoder = encoder.BeginComputePass();

            passEncoder.SetPipeline(shader.Pipeline!);

            if (shader.BindGroup != null)
            {
                passEncoder.SetBindGroup(0, shader.BindGroup);
            }

            passEncoder.DispatchWorkgroups(workgroupCountX, workgroupCountY, workgroupCountZ);
            passEncoder.End();

            var commandBuffer = encoder.Finish();
            _submitArray[0] = commandBuffer;
            _queue!.Submit(_submitArray);

            // Clean up
            commandBuffer.Dispose();
            passEncoder.Dispose();
            encoder.Dispose();
        }

        #endregion

        #region Helpers

        /// <summary>
        /// The device for an operation that is about to call into it, or a NAMED exception when it cannot be used. A disposed
        /// SpawnJS wrapper has a null JSRef, so calling through one throws a bare NullReferenceException from inside the
        /// wrapper - and the interpreter inlines those one-line wrappers, so the stack names only the caller. This says which
        /// object was gone instead (2026-11-06: one such NRE in WebGPUComputeShader's constructor, ~2,250 tests into an ML
        /// sweep's shared-page WebGPU lane, not reproducible alone).
        /// </summary>
        internal GPUDevice RequireDevice(string operation)
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(WebGPUNativeAccelerator), $"{operation}: this WebGPU accelerator has been disposed.");
            var device = _gpuDevice ?? throw new InvalidOperationException($"{operation}: GPU device not initialized.");
            if (device.IsWrapperDisposed)
                throw new ObjectDisposedException(nameof(GPUDevice),
                    $"{operation}: the accelerator's GPUDevice wrapper was disposed while the accelerator was not (IsDeviceLost={IsDeviceLost}). Something outside the accelerator disposed its NativeDevice.");
            return device;
        }

        private void EnsureInitialized()
        {
            if (!_isInitialized)
                throw new InvalidOperationException(
                    "Accelerator not initialized. Call InitializeAsync first.");
        }

        /// <summary>Whether this accelerator's uncaptured-error listener is currently attached.</summary>
        private bool _uncapturedErrorSubscribed;

        /// <summary>
        /// Attach the uncaptured-error listener exactly once, so <see cref="Dispose"/> can detach it.
        /// </summary>
        /// <remarks>
        /// ⚠️ THIS IS A MANAGED LEAK IF IT IS NOT DETACHED, and it leaked every accelerator in the process.
        /// <c>OnUncapturedError</c> is a SpawnJS <c>ActionEvent</c>, so <c>+=</c> routes into
        /// <c>EventTarget</c>'s <b>static</b> <c>CallBackInfos</c> dictionary, keyed by the listener
        /// delegate. <see cref="OnGPUUncapturedError"/> is an INSTANCE method, so that delegate holds
        /// <c>this</c>. With no matching <c>-=</c> the static dictionary pins every WebGPU accelerator ever
        /// created, and through it the Context and everything they reach.
        ///
        /// MEASURED 2026-09-02 by the live-object census in <c>MLTestBase.RunTest</c> (weak refs taken after
        /// Dispose, with a negative control that DID collect): <c>ctxAlive=683/683 accelAlive=683/683</c> on
        /// WebGPU - not one collected across a full sweep - climbing until the Wasm lane died on
        /// "Garbage collector could not allocate 16384u bytes of memory for major heap section".
        ///
        /// ⚠️ It was also subscribed on BOTH initialization paths, so a device that took the second path
        /// registered twice and would have needed two removals. Routing both through here makes the
        /// subscription idempotent as well as reversible.
        /// </remarks>
        private void SubscribeUncapturedError()
        {
            if (_uncapturedErrorSubscribed || _gpuDevice == null) return;
            _gpuDevice.OnUncapturedError += OnGPUUncapturedError;
            _uncapturedErrorSubscribed = true;
        }

        /// <inheritdoc/>
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;

            // ⚠️ DETACH BEFORE DESTROYING THE DEVICE. This is not tidiness - see SubscribeUncapturedError:
            // the listener lives in a STATIC dictionary keyed by the delegate, and that delegate holds this
            // accelerator. Skipping it leaks the accelerator, its Context, and their whole object graph for
            // the life of the page.
            if (_uncapturedErrorSubscribed && _gpuDevice != null)
            {
                try { _gpuDevice.OnUncapturedError -= OnGPUUncapturedError; } catch { }
                _uncapturedErrorSubscribed = false;
            }

            // Dispose cached shaders
            ClearShaderCache();

            _gpuDevice?.Destroy();
            _gpuDevice?.Dispose();
        }

        #endregion
    }
}
