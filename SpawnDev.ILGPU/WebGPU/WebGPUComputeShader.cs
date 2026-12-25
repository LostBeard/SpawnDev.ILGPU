// ---------------------------------------------------------------------------------------
//                               SpawnDev.ILGPU.WebGPU
//                 WebGPU Compute Library for Blazor WebAssembly
//
// File: WebGPUComputeShader.cs
// ---------------------------------------------------------------------------------------

using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.ILGPU.WebGPU
{
    /// <summary>
    /// Represents a WebGPU compute shader.
    /// </summary>
    public sealed class WebGPUComputeShader : IDisposable
    {
        #region Instance

        private GPUShaderModule? _shaderModule;
        private GPUComputePipeline? _pipeline;
        private GPUBindGroup? _bindGroup;
        private GPUBindGroupLayout? _bindGroupLayout;
        // Deferred build (WebGPUBackend.DeferPipelineBuilds): JS stand-ins for the pipeline and its layout, named in batch
        // records while the pipeline builds in the background; _pipeline / _bindGroupLayout stay null until something
        // outside the batch path needs them (the getters), which resolves the stand-in synchronously.
        private SpawnJSObject? _deferredPipeline, _deferredLayout;
        private readonly List<WebGPUBufferBinding> _bindings = new();
        private bool _disposed;

        /// <summary>
        /// Constructs a new compute shader from WGSL source.
        /// </summary>
        internal WebGPUComputeShader(
            WebGPUNativeAccelerator accelerator,
            string wgslSource,
            string entryPoint,
            Dictionary<string, object>? overrideConstants = null,
            string? label = null)
        {
            Accelerator = accelerator ?? throw new ArgumentNullException(nameof(accelerator));
            WGSLSource = wgslSource ?? throw new ArgumentNullException(nameof(wgslSource));
            EntryPoint = entryPoint ?? throw new ArgumentNullException(nameof(entryPoint));

            var device = accelerator.RequireDevice($"Creating compute shader '{label ?? entryPoint}'");

            // Create shader module from WGSL source
            accelerator._lastCompiledWGSL = wgslSource;
            // DEBUG: Store WGSL in a JS global for browser-side inspection (only when verbose logging is on)
            if (Backend.WebGPUBackend.VerboseLogging)
            {
                try { SpawnJSRuntime.Instance.Set("wgslDebug", wgslSource); } catch { }
            }
            // Push validation error scope BEFORE shader/pipeline creation to capture both
            device.PushErrorScope(GPUErrorFilter.Validation);

            var shaderDescriptor = new GPUShaderModuleDescriptor
            {
                Code = wgslSource
            };
            _shaderModule = device.CreateShaderModule(shaderDescriptor)
                ?? throw new InvalidOperationException($"createShaderModule returned null for '{label ?? entryPoint}'.");

            // Create compute pipeline with optional override constants
            var programmableStage = new GPUProgrammableStage
            {
                Module = _shaderModule,
                EntryPoint = entryPoint,
                Constants = overrideConstants
            };

            var pipelineDescriptor = new GPUComputePipelineDescriptor
            {
                Layout = "auto",
                Compute = programmableStage,
                // Kernel name as the pipeline label: names the pipeline in GPUError messages /
                // console warnings AND is what the dispatch-plan timed replay aggregates GPU
                // time by (webgpuDispatchPlan.js replayTimed reads pipeline.label).
                Label = label ?? entryPoint
            };
            _pipeline = device.CreateComputePipeline(pipelineDescriptor)
                ?? throw new InvalidOperationException($"createComputePipeline returned null for '{label ?? entryPoint}'.");

            // Get bind group layout
            _bindGroupLayout = _pipeline.GetBindGroupLayout(0)
                ?? throw new InvalidOperationException($"getBindGroupLayout(0) returned null for '{label ?? entryPoint}'.");

            // Background shader validation. Errors fed into _pendingGpuErrors via AddShaderError
            // so ThrowIfGpuErrors() surfaces them on the NEXT Synchronize. Track the Task so
            // SynchronizeAsync can await it before calling ThrowIfGpuErrors — otherwise the
            // CHECK may not have completed by the time the caller's sync runs, and the queued
            // error leaks into a later dispatch's sync (the rc.13 ILGPUReduceHalfTest leak).
            var capturedModule = _shaderModule;
            accelerator.TrackShaderCheck(CheckShaderAsync(capturedModule, entryPoint, device, accelerator, wgslSource));
        }

        /// <summary>
        /// Builds a compute shader with <c>createComputePipelineAsync</c>: the browser compiles it on a background thread, and several such
        /// compiles run in parallel (the synchronous path compiles at the first submit that needs it, one shader at a time, with the GPU
        /// queue waiting). An invalid shader rejects the pipeline promise, which surfaces here as an exception.
        /// </summary>
        internal static async Task<WebGPUComputeShader> CreateAsync(
            WebGPUNativeAccelerator accelerator,
            string wgslSource,
            string entryPoint,
            Dictionary<string, object>? overrideConstants = null,
            string? label = null)
        {
            var device = accelerator.RequireDevice($"Precompiling compute shader '{label ?? entryPoint}'");
            var module = device.CreateShaderModule(new GPUShaderModuleDescriptor { Code = wgslSource })
                ?? throw new InvalidOperationException($"createShaderModule returned null for '{label ?? entryPoint}'.");
            GPUComputePipeline pipeline;
            try
            {
                pipeline = await device.CreateComputePipelineAsync(new GPUComputePipelineDescriptor
                {
                    Layout = "auto",
                    Compute = new GPUProgrammableStage { Module = module, EntryPoint = entryPoint, Constants = overrideConstants },
                    Label = label ?? entryPoint
                });
            }
            catch
            {
                module.Dispose();
                throw;
            }
            return new WebGPUComputeShader(accelerator, wgslSource, entryPoint, module, pipeline);
        }

        private WebGPUComputeShader(WebGPUNativeAccelerator accelerator, string wgslSource, string entryPoint, GPUShaderModule module, GPUComputePipeline pipeline)
        {
            Accelerator = accelerator;
            WGSLSource = wgslSource;
            EntryPoint = entryPoint;
            _shaderModule = module;
            _pipeline = pipeline ?? throw new InvalidOperationException($"createComputePipelineAsync returned null for '{entryPoint}'.");
            _bindGroupLayout = pipeline.GetBindGroupLayout(0)
                ?? throw new InvalidOperationException($"getBindGroupLayout(0) returned null for '{entryPoint}'.");
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the parent accelerator.
        /// </summary>
        public WebGPUNativeAccelerator Accelerator { get; }

        /// <summary>
        /// Returns the WGSL source code.
        /// </summary>
        public string WGSLSource { get; }

        /// <summary>
        /// Returns the entry point function name.
        /// </summary>
        public string EntryPoint { get; }

        /// <summary>
        /// Returns the shader module.
        /// </summary>
        public GPUShaderModule? ShaderModule => _shaderModule;

        /// <summary>
        /// Returns the compute pipeline.
        /// </summary>
        public GPUComputePipeline? Pipeline { get { ResolveDeferred(); return _pipeline; } }

        /// <summary>True while the pipeline is a deferred build not resolved yet.</summary>
        internal bool IsDeferred => _deferredPipeline is not null && _pipeline is null;

        /// <summary>The object a batch record names for the pipeline: the pipeline, or its deferred stand-in.</summary>
        internal SpawnJSObject BatchPipelineRef => (SpawnJSObject?)_pipeline ?? _deferredPipeline ?? throw new ObjectDisposedException(nameof(WebGPUComputeShader));

        /// <summary>The object a batch record names for the bind group layout: the layout, or its deferred stand-in.</summary>
        internal SpawnJSObject BatchLayoutRef => (SpawnJSObject?)_bindGroupLayout ?? _deferredLayout ?? throw new ObjectDisposedException(nameof(WebGPUComputeShader));

        private void ResolveDeferred()
        {
            if (_deferredPipeline is null || _pipeline is not null) return;
            _pipeline = SpawnJSRuntime.Instance.Call<SpawnJSObject, GPUComputePipeline>("ilgpuWebGPUPlan.resolveDeferred", _deferredPipeline);
            _bindGroupLayout = SpawnJSRuntime.Instance.Call<SpawnJSObject, GPUBindGroupLayout>("ilgpuWebGPUPlan.resolveDeferredLayout", _deferredPipeline);
        }

        /// <summary>
        /// Starts building the pipeline in the background (<c>createComputePipelineAsync</c>) and returns at once; batches that
        /// dispatch it are queued until it is ready (<see cref="Backend.WebGPUBackend.DeferPipelineBuilds"/>).
        /// </summary>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="wgslSource">The WGSL.</param>
        /// <param name="entryPoint">The entry function.</param>
        /// <param name="label">The pipeline's label.</param>
        /// <param name="ahead">No launch needs it yet (only the diagnostic counters look at this).</param>
        internal static WebGPUComputeShader CreateDeferred(WebGPUNativeAccelerator accelerator, string wgslSource, string entryPoint, string? label, bool ahead = false)
        {
            var device = accelerator.RequireDevice($"Creating compute shader '{label ?? entryPoint}'");
            using var pair = SpawnJSRuntime.Instance.Call<GPUDevice, string, string, string, bool, SpawnJSObjectReference>(
                "ilgpuWebGPUPlan.createPipelineDeferred", device, wgslSource, entryPoint, label ?? entryPoint, ahead);
            var shader = new WebGPUComputeShader(accelerator, wgslSource, entryPoint);
            shader._deferredPipeline = pair.Get<SpawnJSObject>(0);
            shader._deferredLayout = pair.Get<SpawnJSObject>(1);
            return shader;
        }

        /// <summary>Ends when the pipeline is built: an empty string, or why the build failed. At once for one that was not deferred.</summary>
        internal Task<string> WhenBuiltAsync() => _deferredPipeline is null || _disposed
            ? Task.FromResult("")
            : SpawnJSRuntime.Instance.CallAsync<SpawnJSObject, string>("ilgpuWebGPUPlan.whenBuilt", _deferredPipeline);

        private WebGPUComputeShader(WebGPUNativeAccelerator accelerator, string wgslSource, string entryPoint)
        {
            Accelerator = accelerator;
            WGSLSource = wgslSource;
            EntryPoint = entryPoint;
        }

        /// <summary>
        /// Returns the current bind group.
        /// </summary>
        public GPUBindGroup? BindGroup
        {
            get
            {
                if (_bindGroupDirty) { RebuildBindGroup(); _bindGroupDirty = false; }
                return _bindGroup;
            }
        }
        private bool _bindGroupDirty;

        /// <summary>
        /// Returns the cached bind group layout (fetched once at construction).
        /// </summary>
        public GPUBindGroupLayout? BindGroupLayout { get { ResolveDeferred(); return _bindGroupLayout; } }

        #endregion

        #region Methods

        /// <summary>
        /// Binds a buffer to the specified binding index.
        /// </summary>
        public WebGPUComputeShader SetBuffer<T>(int bindingIndex, WebGPUBuffer<T> buffer) where T : unmanaged
        {
            if (buffer?.NativeBuffer == null)
                throw new ArgumentNullException(nameof(buffer));

            // Remove any existing binding at this index and insert sorted
            for (int i = _bindings.Count - 1; i >= 0; i--)
            {
                if (_bindings[i].Index == bindingIndex)
                {
                    _bindings.RemoveAt(i);
                    break; // indices are unique
                }
            }

            // Insert in sorted order by index
            var newBinding = new WebGPUBufferBinding(bindingIndex, buffer.NativeBuffer);
            int insertAt = _bindings.BinarySearch(newBinding);
            if (insertAt < 0) insertAt = ~insertAt;
            _bindings.Insert(insertAt, newBinding);

            // Built at the next BindGroup read (Dispatch), once every binding is set. Rebuilding here created a bind group
            // with only the bindings set SO FAR: binding a shader's two buffers in two calls raised a GPU validation error
            // ("Number of entries (1) did not match the expected number of entries (2)") that failed the next dispatch.
            _bindGroupDirty = true;

            return this;
        }

        /// <summary>
        /// Dispatches the compute shader.
        /// </summary>
        public void Dispatch(uint workgroupCountX, uint workgroupCountY = 1, uint workgroupCountZ = 1)
        {
            Accelerator.Dispatch(this, workgroupCountX, workgroupCountY, workgroupCountZ);
        }

        /// <summary>The lines of the shader around an error, and the line in which each variable of the wrong line appears first.</summary>
        private static string LinesAround(string[] lines, int number)
        {
            var result = new System.Text.StringBuilder();
            if (number < 1 || number > lines.Length) return "";
            foreach (System.Text.RegularExpressions.Match name in System.Text.RegularExpressions.Regex.Matches(lines[number - 1], @"\b[a-z]\w*_\w+\b"))
                for (int i = 0; i < number - 4; i++)
                    if (System.Text.RegularExpressions.Regex.IsMatch(lines[i], $@"\b{name.Value}\b")) { result.Append($"\n      {i + 1}: {lines[i].Trim()}"); break; }
            for (int i = Math.Max(0, number - 4); i < Math.Min(lines.Length, number + 2); i++) result.Append($"\n    {(i == number - 1 ? "> " : "  ")}{i + 1}: {lines[i].TrimEnd()}");
            return result.ToString();
        }

        private static async Task CheckShaderAsync(GPUShaderModule shaderModule, string entryPoint, GPUDevice device, WebGPUNativeAccelerator accelerator, string source)
        {
            try
            {
                // Always pop the error scope - leaving it open leaks and masks subsequent errors
                using var error = await device.PopErrorScope();
                if (error != null)
                {
                    // ALWAYS build the error message and feed into pending errors for hard failure.
                    // Invalid shader = throw on next sync. No silent zeros.
                    var errorMsg = $"[WebGPU] Shader '{entryPoint}' failed validation: {error.Message}";
                    if (Backend.WebGPUBackend.VerboseLogging)
                        Backend.WebGPUBackend.Log(errorMsg);

                    // Get detailed compilation info for the error message
                    try
                    {
                        using var info = await shaderModule.GetCompilationInfo();
                        string[]? lines = null;
                        foreach (var msg in info.Messages)
                        {
                            if (msg.Type == "error")
                            {
                                errorMsg += $"\n  L{msg.LineNum}:{msg.LinePos} - {msg.Message}{LinesAround(lines ??= source.Split('\n'), (int)msg.LineNum)}";
                                if (Backend.WebGPUBackend.VerboseLogging)
                                    Backend.WebGPUBackend.Log($"[WGSL-ERROR] {entryPoint} L{msg.LineNum}:{msg.LinePos} - {msg.Message}");
                            }
                        }
                    }
                    catch { }

                    // Feed into pending errors so ThrowIfGpuErrors() surfaces the REAL error
                    accelerator.AddShaderError(errorMsg);
                }
                else if (Backend.WebGPUBackend.VerboseLogging)
                {
                    // No validation error - still check for warnings if verbose
                    using var info = await shaderModule.GetCompilationInfo();
                    foreach (var msg in info.Messages)
                    {
                        if (msg.Type == "warning")
                            Backend.WebGPUBackend.Log($"[WGSL-WARNING] {entryPoint} L{msg.LineNum}:{msg.LinePos} - {msg.Message}");
                    }
                }
            }
            catch (Exception ex)
            {
                // Don't swallow - feed the exception into pending errors
                var msg = $"[WebGPU] Shader check failed for '{entryPoint}': {ex.Message}";
                if (Backend.WebGPUBackend.VerboseLogging)
                    Backend.WebGPUBackend.Log(msg);
                accelerator.AddShaderError(msg);
            }
        }

        private void RebuildBindGroup()
        {
            var device = Accelerator.NativeDevice;
            if (device == null || _bindGroupLayout == null)
                return;

            // Dispose old bind group
            _bindGroup?.Dispose();

            // Create new bind group (bindings are already sorted by index)
            var entries = new GPUBindGroupEntry[_bindings.Count];
            for (int i = 0; i < _bindings.Count; i++)
            {
                entries[i] = new GPUBindGroupEntry
                {
                    Binding = (uint)_bindings[i].Index,
                    Resource = new GPUBufferBinding { Buffer = _bindings[i].Buffer }
                };
            }

            var descriptor = new GPUBindGroupDescriptor
            {
                Layout = _bindGroupLayout,
                Entries = entries
            };

            _bindGroup = device.CreateBindGroup(descriptor);
        }

        /// <inheritdoc/>
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;

            _bindGroup?.Dispose();
            _pipeline?.Dispose();
            _deferredPipeline?.Dispose();
            _deferredLayout?.Dispose();
            _shaderModule?.Dispose();
            _bindGroupLayout?.Dispose();
        }

        #endregion

        #region Nested Types

        private readonly struct WebGPUBufferBinding : IComparable<WebGPUBufferBinding>
        {
            public WebGPUBufferBinding(int index, GPUBuffer buffer)
            {
                Index = index;
                Buffer = buffer;
            }

            public int Index { get; }
            public GPUBuffer Buffer { get; }

            public int CompareTo(WebGPUBufferBinding other) => Index.CompareTo(other.Index);
        }

        #endregion
    }
}
