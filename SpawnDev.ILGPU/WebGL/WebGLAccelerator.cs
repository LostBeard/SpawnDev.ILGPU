using System.Diagnostics.CodeAnalysis;
// ---------------------------------------------------------------------------------------
//                               SpawnDev.ILGPU.WebGL
//                 WebGL2 Compute Library for Blazor WebAssembly
//
// File: WebGLAccelerator.cs
// ---------------------------------------------------------------------------------------

using global::ILGPU;
using global::ILGPU.Backends;
using global::ILGPU.Runtime;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;
using GL = SpawnDev.SpawnJS.JSObjects.GL;
using SpawnDev.ILGPU.WebGL.Backend;
using System.Collections.Concurrent;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.InteropServices;
using Array = System.Array;

namespace SpawnDev.ILGPU.WebGL
{
    /// <summary>
    /// WebGL2 accelerator implementation for ILGPU.
    /// All GL calls are offloaded to a dedicated Web Worker for main-thread responsiveness.
    /// </summary>
    public class WebGLAccelerator : KernelAccelerator<WebGLCompiledKernel, WebGLKernel>,
        global::ILGPU.Algorithms.IScatterProvider
    {
        /// <summary>Last GLSL source dispatched to the worker. Captured for diagnostics.</summary>
        public static string? LastGeneratedGLSL { get; private set; }
        /// <summary>Callback invoked whenever a GLSL shader is compiled.</summary>
        public static Action<string, string>? OnShaderCompiled { get; set; }

        /// <summary>
        /// True if the WebGL context has been lost (driver crash, GPU reset, etc.).
        /// </summary>
        public bool IsContextLost { get; private set; }

        /// <summary>
        /// Fired when the WebGL context is lost. Parameter is a description message.
        /// </summary>
        public event Action<string>? ContextLost;

        /// <summary>
        /// Gets the WebGL backend used for kernel compilation.
        /// </summary>
        public WebGLBackend Backend { get; private set; } = null!;

        /// <summary>
        /// Effective F64 emulation mode for kernels compiled on this accelerator. Reads
        /// from / writes to the underlying <see cref="WebGLBackend.F64Mode"/>. Use this
        /// to flip between Dekker (fast, ~48-53 bit), Ozaki (strict IEEE 754), and
        /// Disabled (f32 promotion) without recreating the accelerator. Kernels compiled
        /// before the flip retain their original mode in cache; new compilations pick up
        /// the change. See <see cref="AcceleratorRequirements.RequiresFloat64Strict"/>
        /// for the consumer-facing path that auto-promotes to Ozaki.
        /// </summary>
        public F64EmulationMode F64Mode
        {
            get => Backend.F64Mode;
            set => Backend.F64Mode = value;
        }

        /// <summary>
        /// Gets the OffscreenCanvas used for the WebGL2 context (transferred to worker).
        /// </summary>
        public OffscreenCanvas Canvas { get; private set; } = null!;

        /// <summary>
        /// Method info for the static RunKernel method used by kernel launchers.
        /// </summary>
        public static readonly MethodInfo RunKernelMethod = typeof(WebGLAccelerator).GetMethod(
            nameof(RunKernel),
            BindingFlags.Public | BindingFlags.Static)!;

        /// <summary>
        /// Controls verbose logging output.
        /// </summary>
        public static bool VerboseLogging { get; set; } = false;

        /// <summary>
        /// Diagnostic, off by default: accelerators created while it is <c>true</c> run a small draw with a known answer after
        /// every GPU worker operation (dispatch, upload, copy, free, readback) and before every dispatch. The first wrong answer
        /// names that operation and the ones before it (browser console, and the failed dispatch's error). Apple's GPU can abort
        /// work silently (zeros, no error, the context not reported lost), after which unrelated later kernels fail. Costs a
        /// small draw and a GPU readback per operation.
        /// </summary>
        public static bool DebugDispatchCanary { get; set; } = false;

        /// <summary>
        /// Writes a message to the console.
        /// Caller MUST check <see cref="VerboseLogging"/> BEFORE constructing the message string.
        /// </summary>
        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
        internal static void Log(string message) => Console.WriteLine(message);

        // ---- Dedicated GL Worker ----
        private Worker? _glWorker;
        private bool _workerInitialized;
        private bool _workerMessageHandlerAttached;

        /// <summary>
        /// Monotonically increasing dispatch ID for correlating worker responses.
        /// </summary>
        private int _nextDispatchId;

        /// <summary>
        /// Monotonically increasing buffer ID for GPU-resident buffer tracking in the worker.
        /// </summary>
        private int _nextWorkerBufferId;

        /// <summary>
        /// Monotonically increasing readback request ID.
        /// </summary>
        private int _nextReadbackRequestId;

        /// <summary>
        /// Monotonically increasing blit request ID.
        /// </summary>
        private int _nextBlitRequestId;

        /// <summary>
        /// Pending dispatches awaiting worker responses, keyed by dispatch ID.
        /// </summary>
        private readonly ConcurrentDictionary<int, PendingDispatch> _pendingDispatches = new();

        /// <summary>
        /// Pending readback requests awaiting worker responses, keyed by request ID.
        /// </summary>
        private readonly ConcurrentDictionary<int, PendingReadback> _pendingReadbacks = new();

        /// <summary>
        /// Pending blit requests awaiting worker ImageBitmap responses, keyed by request ID.
        /// The draw action is invoked synchronously inside the message handler so no JS event
        /// loop turn can clear the canvas between the blit and the DrawImage call.
        /// </summary>
        private record PendingBlit(TaskCompletionSource Tcs, Action<ImageBitmap>? Draw);
        private readonly ConcurrentDictionary<int, PendingBlit> _pendingBlits = new();

        /// <summary>
        /// Pending work tasks for fire-and-forget dispatch. Awaited by SynchronizeAsync.
        /// </summary>
        internal List<Task> PendingWorkTasks { get; } = new List<Task>();

        /// <summary>
        /// Awaits every pending dispatch, taking them out of <see cref="PendingWorkTasks"/> FIRST: a dispatch that faulted
        /// reports its error to this one awaiter. The list used to be cleared only after a successful await, so one failed
        /// dispatch (a refused kernel) stayed in it and every later SynchronizeAsync / readback on the accelerator threw
        /// that same old error (StoreAddress_OffSlotStore failed with StoreAddress_OneSiteManyElements' error, 2026-10-26).
        /// </summary>
        internal async Task DrainPendingWorkAsync()
        {
            if (PendingWorkTasks.Count == 0) return;
            var pending = PendingWorkTasks.ToArray();
            PendingWorkTasks.Clear();
            await Task.WhenAll(pending);
        }

        // ---- Reflection cache: avoids per-dispatch GetProperty calls ----
        private static readonly ConcurrentDictionary<Type, ReflectionMetadataCache> _reflectionCache = new();

        private class ReflectionMetadataCache
        {
            public PropertyInfo? BaseViewProperty { get; set; }
        }

        [DynamicDependency(nameof(global::SpawnDev.ILGPU.BrowserTrimRoots.ViewMembers), typeof(global::SpawnDev.ILGPU.BrowserTrimRoots))]
        [UnconditionalSuppressMessage("Trimming", "IL2070", Justification = global::ILGPU.Util.TrimmingAnnotations.RootedViewMembers)]
        private static ReflectionMetadataCache GetOrCreateReflectionCache(Type type)
        {
            return _reflectionCache.GetOrAdd(type, t =>
            {
                var flags = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
                return new ReflectionMetadataCache
                {
                    BaseViewProperty = t.GetProperty("BaseView", flags),
                };
            });
        }

        /// <summary>
        /// Resolves any ILGPU buffer or view object to its underlying <see cref="WebGLMemoryBuffer"/>.
        /// Handles MemoryBuffer, MemoryBuffer2D, ArrayView, ArrayView2D, etc. via the same
        /// reflection-based BaseView fallback used by kernel argument marshalling.
        /// </summary>
        public WebGLMemoryBuffer? GetWebGLMemoryBuffer(object bufferOrView)
        {
            IArrayView? arrayView = bufferOrView as IArrayView;
            if (arrayView == null && bufferOrView != null)
            {
                var refCache = GetOrCreateReflectionCache(bufferOrView.GetType());
                if (refCache.BaseViewProperty != null)
                    arrayView = refCache.BaseViewProperty.GetValue(bufferOrView) as IArrayView;
            }
            if (arrayView == null) return null;

            var contiguous = arrayView as IContiguousArrayView;
            if (contiguous == null)
            {
                var viewRefCache = GetOrCreateReflectionCache(arrayView.GetType());
                contiguous = (viewRefCache.BaseViewProperty != null
                    ? viewRefCache.BaseViewProperty.GetValue(arrayView)
                    : arrayView) as IContiguousArrayView;
            }
            return contiguous?.Buffer as WebGLMemoryBuffer;
        }

        #region Construction

        private WebGLAccelerator(Context context, Device device) : base(context, device) { }

        /// <summary>
        /// The most transform-feedback output components a program may have on this device
        /// (<c>MAX_TRANSFORM_FEEDBACK_INTERLEAVED_COMPONENTS</c>; WebGL2 guarantees 64). Every output varying is one scalar
        /// component.
        /// </summary>
        private int _maxTransformFeedbackComponents;

        /// <summary>
        /// Program ids whose GLSL source and varying names the GL worker has been sent. A program's source goes with its
        /// first dispatch only; the worker keeps the program (or its compile error) by id. Cleared when the context is
        /// restored, since the worker then drops its programs.
        /// </summary>
        private readonly HashSet<int> _programsSentToWorker = new();

        /// <summary>
        /// Creates a new WebGL2 accelerator with a dedicated GL worker.
        /// </summary>
        public static WebGLAccelerator Create(Context context, WebGLILGPUDevice device, WebGLBackendOptions? options)
        {
            var accelerator = new WebGLAccelerator(context, device);
            accelerator._maxTransformFeedbackComponents = device.NativeDevice.MaxTransformFeedbackInterleavedComponents;
            var canvas = device.NativeDevice.CreateOffscreenCanvas();
            accelerator.Canvas = canvas;
            accelerator.Backend = new WebGLBackend(context, options ?? WebGLBackendOptions.Default)
            {
                GuardAppleCompiler = WebGLBackend.IsAppleRenderer(device.NativeDevice.Name),
            };
            accelerator.Init(accelerator.Backend);
            accelerator.DefaultStream = accelerator.CreateStreamInternal();

            // Initialize the dedicated GL worker
            accelerator.InitializeGLWorker();

            if (VerboseLogging) Log($"[WebGL] Accelerator created with dedicated GL worker: {device.NativeDevice.Name}");
            if (VerboseLogging) Log($"[WebGL] Max TF Components: {device.NativeDevice.MaxTransformFeedbackInterleavedComponents}");

            return accelerator;
        }

        #endregion

        #region GL Worker Initialization

        /// <summary>
        /// Creates the dedicated GL worker by loading glWorker.js from the library's static assets.
        /// Transfers the OffscreenCanvas to the worker.
        /// </summary>
        // Every GL worker payload is marshalled by SpawnJS reflecting over its properties. A class-level
        // [DynamicallyAccessedMembers] is NOT enough: a payload stored in a List<object> (kernel params, outputs) lost
        // every getter in a trimmed build (Arg_GetMethNotFnd). DynamicDependency roots them whenever this method is kept,
        // and this method runs for every WebGL accelerator.
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.PublicConstructors, typeof(GLWorkerInitMessage))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.PublicConstructors, typeof(GLWorkerAllocBufferMessage))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.PublicConstructors, typeof(GLWorkerRetypeBufferMessage))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.PublicConstructors, typeof(GLWorkerUploadBufferMessage))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.PublicConstructors, typeof(GLWorkerUploadRangeMessage))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.PublicConstructors, typeof(GLWorkerCopyBufferMessage))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.PublicConstructors, typeof(GLWorkerScatterMessage))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.PublicConstructors, typeof(GLWorkerFreeBufferMessage))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.PublicConstructors, typeof(GLWorkerReadbackMessage))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.PublicConstructors, typeof(GLWorkerBlitMessage))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.PublicConstructors, typeof(GLWorkerDispatchMessage))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.PublicConstructors, typeof(GLParamBufferRef))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.PublicConstructors, typeof(GLParamScalarEmu64))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.PublicConstructors, typeof(GLParamScalar))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.PublicConstructors, typeof(GLParamStruct))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.PublicConstructors, typeof(GLUniformField))]
        [DynamicDependency(DynamicallyAccessedMemberTypes.PublicProperties | DynamicallyAccessedMemberTypes.PublicConstructors, typeof(GLOutputEntry))]
        private void InitializeGLWorker()
        {
            // Load worker from the library's static web assets (cache-bust to pick up changes)
            var workerUrl = $"_content/SpawnDev.ILGPU/glWorker.js?v={DateTime.UtcNow.Ticks}";
            _glWorker = new Worker(workerUrl);

            // Transfer OffscreenCanvas to the worker
            // Canvas must be both a property of the message AND in the transfer list
            var initMsg = new GLWorkerInitMessage { canvas = Canvas, canary = DebugDispatchCanary ? "all" : Backend.GuardAppleCompiler ? "guard" : null };
            _glWorker.PostMessage(initMsg, new object[] { Canvas.JSRef! });

            _workerInitialized = true;

            // Attach message handler now (not on first dispatch) so readback
            // responses are received even before any kernel has been dispatched.
            _workerMessageHandlerAttached = true;

            // ⚠️ HELD IN FIELDS, NOT WRITTEN INLINE. Every `+=` on an interop event needs an equal `-=`, or
            // it leaks: these are SpawnJS ActionEvents, so `+=` stores the delegate in EventTarget's STATIC
            // CallBackInfos dictionary keyed by that delegate, and only RemoveEventListener takes it out.
            // Both closures capture `this`, so a missing `-=` pins this accelerator - and its Context, and
            // everything they reach - for the life of the page.
            //
            // ⚠️ Written inline as `+= (msg) => ...` the leak was not merely forgotten, it was IMPOSSIBLE to
            // fix at the call site: a lambda creates a fresh delegate instance every time, so there is no
            // reference left to pass to `-=`. Storing them is what makes detaching possible at all.
            //
            // MEASURED 2026-09-02 (live-object census in MLTestBase.RunTest - weak refs taken after Dispose,
            // with a negative control that DID collect): accelAlive=682/682 on WebGL. Not one collected
            // across a full sweep, climbing until the browser lane died on "Garbage collector could not
            // allocate 16384u bytes of memory for major heap section".
            _workerMessageHandler = (msg) => HandleWorkerResponse(msg);
            _workerErrorHandler = (_) =>
            {
                foreach (var kvp in _pendingDispatches)
                {
                    if (_pendingDispatches.TryRemove(kvp.Key, out var p))
                        p.Tcs.TrySetException(new Exception("[WebGL] GL Worker error during kernel execution"));
                }
            };
            _glWorker.OnMessage += _workerMessageHandler;
            _glWorker.OnError += _workerErrorHandler;

            if (VerboseLogging) Log("[WebGL] GL Worker initialized and OffscreenCanvas transferred");
        }


        #endregion

        #region Kernel Management

        /// <summary>
        /// Refuses a kernel with more output varyings than the device's transform feedback can capture: the program
        /// would fail to link on its first dispatch. Codecs 10-26: the serial Inflate step kernel had 158 (155 store
        /// sites of one view), and its dispatch message exhausted the heap before the link error could be seen.
        /// </summary>
        private void ValidateTransformFeedback(WebGLCompiledKernel compiledKernel)
        {
            int components = compiledKernel.OutputVaryings.Count;
            if (_maxTransformFeedbackComponents > 0 && components > _maxTransformFeedbackComponents)
            {
                var kernelName = compiledKernel.EntryPoint.MethodInfo?.Name ?? "glsl_kernel";
                throw new UnsupportedKernelFeatureException(
                    $"{components} transform feedback outputs in kernel '{kernelName}'",
                    AcceleratorType.WebGL,
                    $"This device captures at most {_maxTransformFeedbackComponents} output components per thread " +
                    "(MAX_TRANSFORM_FEEDBACK_INTERLEAVED_COMPONENTS): every store site of an output view is one. A kernel " +
                    "that writes many elements per thread needs scatter stores: declare " +
                    "AcceleratorRequirements.RequiresScatterStores to select another backend.");
            }
        }

        /// <inheritdoc/>
        protected override WebGLKernel CreateKernel(WebGLCompiledKernel compiledKernel)
        {
            ValidateTransformFeedback(compiledKernel);
            LastGeneratedGLSL = compiledKernel.GLSLSource;
            var kernelName = compiledKernel.EntryPoint.MethodInfo?.Name ?? "glsl_kernel";
            try { OnShaderCompiled?.Invoke(kernelName, compiledKernel.GLSLSource); } catch { }
            return new WebGLKernel(this, compiledKernel, null);
        }

        /// <inheritdoc/>
        public override bool SupportsBoxedLaunch => true;

        /// <inheritdoc/>
        protected override Task BeforeKernelCompileAsync() => BrowserYield.ToEventLoopAsync();

        /// <inheritdoc/>
        protected override WebGLKernel CreateKernel(WebGLCompiledKernel compiledKernel, MethodInfo launcher)
        {
            ValidateTransformFeedback(compiledKernel);
            LastGeneratedGLSL = compiledKernel.GLSLSource;
            var kernelName = compiledKernel.EntryPoint.MethodInfo?.Name ?? "glsl_kernel";
            try { OnShaderCompiled?.Invoke(kernelName, compiledKernel.GLSLSource); } catch { }
            return new WebGLKernel(this, compiledKernel, launcher);
        }

        /// <inheritdoc/>
        protected override MethodInfo GenerateKernelLauncherMethod(WebGLCompiledKernel kernel, int customGroupSize)
        {
            var parameters = kernel.EntryPoint.Parameters;
            var indexType = kernel.EntryPoint.KernelIndexType;
            var argTypes = new List<Type> { typeof(Kernel), typeof(AcceleratorStream), indexType };
            for (int i = 0; i < parameters.Count; i++) argTypes.Add(parameters[i]);

            var dynamicMethod = new DynamicMethod("WebGLLauncher", typeof(void), argTypes.ToArray(), typeof(WebGLAccelerator).Module);
            var ilGenerator = dynamicMethod.GetILGenerator();
            var argsLocal = ilGenerator.DeclareLocal(typeof(object[]));

            ilGenerator.Emit(OpCodes.Ldc_I4, parameters.Count);
            ilGenerator.Emit(OpCodes.Newarr, typeof(object));
            ilGenerator.Emit(OpCodes.Stloc, argsLocal);

            for (int i = 0; i < parameters.Count; i++)
            {
                ilGenerator.Emit(OpCodes.Ldloc, argsLocal);
                ilGenerator.Emit(OpCodes.Ldc_I4, i);
                ilGenerator.Emit(OpCodes.Ldarg, i + 3);
                var paramType = parameters[i];
                if (paramType.IsValueType) ilGenerator.Emit(OpCodes.Box, paramType);
                ilGenerator.Emit(OpCodes.Stelem_Ref);
            }

            ilGenerator.Emit(OpCodes.Ldarg_0);
            ilGenerator.Emit(OpCodes.Ldarg_1);
            ilGenerator.Emit(OpCodes.Ldarg_2);
            if (indexType.IsValueType) ilGenerator.Emit(OpCodes.Box, indexType);

            ilGenerator.Emit(OpCodes.Ldloc, argsLocal);
            ilGenerator.EmitCall(OpCodes.Call, RunKernelMethod, null);
            ilGenerator.Emit(OpCodes.Ret);

            return dynamicMethod;
        }

        #endregion

        #region Worker Buffer Management

        /// <summary>
        /// Allocates a unique buffer ID for the GL worker.
        /// </summary>
        internal int AllocateWorkerBufferId() => Interlocked.Increment(ref _nextWorkerBufferId);

        /// <summary>
        /// Texture-format changes since process start (diagnostic; every WebGL accelerator): a kernel bound a buffer as another
        /// texture type than the buffer's (an R32F float view and an R32I int / sub-word view of one buffer), and the worker
        /// re-created its texture and re-uploaded the whole buffer. A buffer every kernel binds as one type (a Half KV cache:
        /// R32I in the kernels that write it and in those that read it) changes at most once, on its first kernel after a copy
        /// or memset created it as float. BackendTestBase.WebGLTextureRetypes.
        /// </summary>
        public static long BufferRetypeCount => Interlocked.Read(ref s_bufferRetypeCount);
        private static long s_bufferRetypeCount;

        /// <summary>
        /// Ensures a WebGLMemoryBuffer is allocated and uploaded in the GL worker.
        /// Called before dispatch for any buffer that needs to exist in the worker.
        /// </summary>
        internal void EnsureBufferInWorker(WebGLMemoryBuffer memBuffer, string glslType)
        {
            // 🔴 NAMED, NOT `!`. `_glWorker` is set to null by DisposeAccelerator_SyncRoot, so the
            // null-forgiving operator that used to stand here was an assertion the field's own lifetime
            // contradicts - and when it was wrong the only thing the caller got was a bare
            // NullReferenceException inside this method, with no way to tell WHICH dereference produced it.
            // That is precisely what the 2026-09-15 overnight sweep reported for
            // WebGLTests.Vad_Reset_ReproducesTheStreamExactly, and the reason it could not be actioned from
            // the log. The sibling entry points (WorkerCopyBuffer, WorkerScatter) ALREADY threw this exact
            // InvalidOperationException and then called straight into this unguarded method - one job, two
            // paths, a guard on only one of them.
            if (_glWorker == null)
                throw new InvalidOperationException(
                    $"GL worker not initialized (or already disposed) while binding buffer {memBuffer.WorkerBufferId} " +
                    $"({memBuffer.LengthInBytes} bytes, glslType '{glslType}') for dispatch.");

            if (!memBuffer.IsAllocatedInWorker)
            {
                memBuffer.GlslType = glslType;
                // Allocate in worker
                _glWorker.PostMessage(new GLWorkerAllocBufferMessage
                {
                    bufferId = memBuffer.WorkerBufferId,
                    byteSize = (int)memBuffer.LengthInBytes,
                    glslType = glslType
                });
                memBuffer.IsAllocatedInWorker = true;
                memBuffer.NeedsUpload = true; // Fresh alloc always needs initial data
            }
            else if (glslType != null && !string.Equals(memBuffer.GlslType, glslType, StringComparison.Ordinal))
            {
                // Allocated earlier with another type - typically the default "float" by a device copy, scatter or memset that ran
                // before any kernel bound the buffer. Its texture must be the type this kernel samples it as, or the draw fails
                // (an isampler2D over an R32F texture is INVALID_OPERATION): DeviceVectorIndex's grown int `valid` buffer read
                // back all zeros (KernelOutput_AfterTwoGrowthsAndManySmallHostWrites_IsWritten). The worker keeps the bytes.
                _glWorker.PostMessage(new GLWorkerRetypeBufferMessage { bufferId = memBuffer.WorkerBufferId, glslType = glslType });
                memBuffer.GlslType = glslType;
                Interlocked.Increment(ref s_bufferRetypeCount);
            }

            if (memBuffer.NeedsUpload)
            {
                UploadBufferToWorker(memBuffer);
            }
        }

        /// <summary>
        /// Uploads CPU-side buffer data to the GL worker.
        /// Creates a copy of the data and transfers it (zero-copy for the copy).
        /// </summary>
        private void UploadBufferToWorker(WebGLMemoryBuffer memBuffer)
        {
            if (memBuffer.BackingArray == null) return;

            if (_glWorker == null)
                throw new InvalidOperationException(
                    $"GL worker not initialized (or already disposed) while uploading buffer {memBuffer.WorkerBufferId} " +
                    $"({memBuffer.LengthInBytes} bytes).");

            // Create a copy to transfer (original stays intact on main thread)
            using var dataCopy = memBuffer.BackingArray.Slice();
            // Slice() over a DETACHED ArrayBuffer (one already transferred to the worker) hands back a view
            // with nothing behind it, and `dataCopy.Buffer` was dereferenced unchecked - the second candidate
            // for the same bare NullReferenceException this method used to raise. Both are declared
            // non-nullable and both come back across interop, which is exactly where a declared type stops
            // being a guarantee. Say which one it was.
            if (dataCopy is null)
                throw new InvalidOperationException(
                    $"backing array for buffer {memBuffer.WorkerBufferId} could not be sliced " +
                    $"({memBuffer.LengthInBytes} bytes) - detached ArrayBuffer?");
            var copyBuffer = dataCopy.Buffer;
            if (copyBuffer is null)
                throw new InvalidOperationException(
                    $"backing array for buffer {memBuffer.WorkerBufferId} has no ArrayBuffer to transfer " +
                    $"(detached?) while uploading {memBuffer.LengthInBytes} bytes.");

            _glWorker.PostMessage(new GLWorkerUploadBufferMessage
            {
                bufferId = memBuffer.WorkerBufferId,
                buffer = copyBuffer,
                byteOffset = 0,
                byteLength = (int)memBuffer.LengthInBytes
            }, new object[] { copyBuffer });

            memBuffer.NeedsUpload = false;
        }

        /// <summary>
        /// Writes <paramref name="length"/> bytes of the buffer's host mirror, starting at
        /// <paramref name="byteOffset"/>, into the worker's copy at the same offset - IN ORDER with the dispatches
        /// already posted. For a host write to a buffer that already lives in the worker.
        /// </summary>
        internal void UploadRangeToWorker(WebGLMemoryBuffer memBuffer, int byteOffset, int length)
        {
            if (length <= 0 || memBuffer.BackingArray == null) return;
            if (_glWorker == null)
                throw new InvalidOperationException(
                    $"GL worker not initialized (or already disposed) while uploading {length} bytes of buffer {memBuffer.WorkerBufferId}.");
            using var range = memBuffer.BackingArray.Slice(byteOffset, byteOffset + length);
            var rangeBuffer = range.Buffer
                ?? throw new InvalidOperationException($"backing array range of buffer {memBuffer.WorkerBufferId} has no ArrayBuffer (detached?)");
            _glWorker.PostMessage(new GLWorkerUploadRangeMessage
            {
                bufferId = memBuffer.WorkerBufferId,
                buffer = rangeBuffer,
                byteOffset = 0,
                byteLength = length,
                dstByteOffset = byteOffset
            }, new object[] { rangeBuffer });
        }

        /// <summary>
        /// Sends a freeBuffer message to the GL worker.
        /// </summary>
        internal void FreeWorkerBuffer(int workerBufferId)
        {
            _glWorker?.PostMessage(new GLWorkerFreeBufferMessage { bufferId = workerBufferId });
        }

        /// <summary>
        /// Worker-side GPU→GPU copy. The worker's <c>entry.data</c> is the canonical
        /// post-kernel state for any buffer that was a kernel output — the CPU-side
        /// <c>_backingArray</c> is NEVER refreshed by a Transform Feedback write, only
        /// by an explicit <see cref="ReadbackAndGetUint8ArrayAsync"/>. Routing GPU→GPU
        /// CopyTo/CopyFrom through the main thread reads stale zeros from _backingArray
        /// and silently produces a destination of zeros.
        ///
        /// This method bypasses the main thread entirely: it ensures both buffers are
        /// allocated in the worker (uploading any CPU-dirty data first via
        /// <see cref="EnsureBufferInWorker"/>) and posts a <c>copyBuffer</c> message that
        /// the worker handles in-order with prior dispatches. The destination texture is
        /// re-uploaded inside the worker so subsequent dispatches see the new bytes.
        ///
        /// After this call the destination's worker entry.data is correct; the
        /// destination's CPU _backingArray is left stale (a subsequent
        /// <see cref="ReadbackAndGetUint8ArrayAsync"/> will refresh it).
        /// </summary>
        internal void WorkerCopyBuffer(
            WebGLMemoryBuffer source, long srcByteOffset,
            WebGLMemoryBuffer destination, long dstByteOffset,
            long byteLength)
        {
            if (_glWorker == null)
                throw new InvalidOperationException("GL worker not initialized");
            EnsureBufferInWorker(source, source.GlslType);
            EnsureBufferInWorker(destination, destination.GlslType);
            _glWorker.PostMessage(new GLWorkerCopyBufferMessage
            {
                srcBufferId = source.WorkerBufferId,
                srcByteOffset = (int)srcByteOffset,
                dstBufferId = destination.WorkerBufferId,
                dstByteOffset = (int)dstByteOffset,
                byteLength = (int)byteLength
            });
        }

        /// <summary>
        /// GPGPU scatter: dst[destIndex[i]] = src[i] for i in [0, n). WebGL2 transform feedback is
        /// gather-only, so scatter is done by rasterizing one GL_POINT per element at the destination
        /// texel and writing the value in the fragment shader (see glWorker.js handleScatter). The
        /// result lives in the destination's GPU TEXTURE (zero-copy — the next op reads it directly);
        /// the destination's CPU mirror is marked stale and refreshed lazily only on host readback.
        /// dst/src must share the element type; destIndex is int. Building block for WebGL RadixSort.
        /// </summary>
        internal void WorkerScatter(
            WebGLMemoryBuffer destination,
            WebGLMemoryBuffer source,
            WebGLMemoryBuffer destIndex,
            int count,
            int componentsPerElement = 1)
        {
            if (_glWorker == null)
                throw new InvalidOperationException("GL worker not initialized");
            EnsureBufferInWorker(destination, destination.GlslType);
            EnsureBufferInWorker(source, source.GlslType);
            EnsureBufferInWorker(destIndex, destIndex.GlslType);
            _glWorker.PostMessage(new GLWorkerScatterMessage
            {
                dstBufferId = destination.WorkerBufferId,
                srcBufferId = source.WorkerBufferId,
                destBufferId = destIndex.WorkerBufferId,
                n = count,
                cpe = componentsPerElement // 1 for 32-bit, 2 for i64/f64 (two texels per element)
            });
        }

        /// <summary>
        /// Public GPGPU scatter over ILGPU views/buffers: destination[destIndex[i]] = source[i] for
        /// i in [0, count). destination and source must share the element type; destIndex is int.
        /// The result lives in the destination's GPU texture (zero-copy); a later CopyToHostAsync
        /// refreshes the CPU mirror lazily. Building block for a WebGL multi-pass RadixSort.
        /// </summary>
        public void Scatter(object destination, object source, object destIndex, int count,
            string valueGlslType = "int", int componentsPerElement = 1)
        {
            var dst = GetWebGLMemoryBuffer(destination)
                ?? throw new ArgumentException("Scatter: destination is not a WebGL buffer/view", nameof(destination));
            var src = GetWebGLMemoryBuffer(source)
                ?? throw new ArgumentException("Scatter: source is not a WebGL buffer/view", nameof(source));
            var idx = GetWebGLMemoryBuffer(destIndex)
                ?? throw new ArgumentException("Scatter: destIndex is not a WebGL buffer/view", nameof(destIndex));
            // The scattered values render into a color-renderable texture of the matching type
            // (R32I/R32UI in core WebGL2; R32F needs EXT_color_buffer_float). A buffer only ever used
            // in scatter (never a kernel dispatch) keeps the default GlslType "float"; set the real
            // types so the worker allocates the right texture format. Dest indices are always int.
            // componentsPerElement = 2 for i64/f64 (stored as two texels per element); the worker
            // scatters n*cpe texels, mapping int-slot j -> element j/cpe at destIndex[element]*cpe + j%cpe.
            dst.GlslType = valueGlslType;
            src.GlslType = valueGlslType;
            idx.GlslType = "int";
            WorkerScatter(dst, src, idx, count, componentsPerElement);
        }

        /// <summary>
        /// Requests readback of a specific buffer from the GL worker and returns a Uint8Array view.
        /// This is the only path for GPU→CPU data transfer.
        /// </summary>
        internal async Task<Uint8Array> ReadbackAndGetUint8ArrayAsync(
            WebGLMemoryBuffer memBuffer, long sourceByteOffset = 0, long? copyBytes = null)
        {
            // Ensure the buffer exists in the worker (handles readback before any dispatch)
            EnsureBufferInWorker(memBuffer, memBuffer.GlslType);

            // Wait for any pending dispatches first
            await DrainPendingWorkAsync();

            // Request readback from worker
            var requestId = Interlocked.Increment(ref _nextReadbackRequestId);
            var tcs = new TaskCompletionSource<ArrayBuffer>();
            _pendingReadbacks[requestId] = new PendingReadback { Tcs = tcs, MemoryBuffer = memBuffer };

            _glWorker!.PostMessage(new GLWorkerReadbackMessage
            {
                bufferId = memBuffer.WorkerBufferId,
                requestId = requestId
            });

            // Wait for the worker to respond with the data
            var resultBuffer = await tcs.Task;

            // Update the CPU-side backing array
            memBuffer.ReplaceArrayBuffer(resultBuffer);

            // Return the requested slice
            if (memBuffer.BackingArray == null) return new Uint8Array();
            return copyBytes == null
                ? memBuffer.BackingArray.SubArray(sourceByteOffset)
                : memBuffer.BackingArray.SubArray(sourceByteOffset, copyBytes.Value + sourceByteOffset);
        }

        /// <summary>
        /// Requests the GL worker to create an ImageBitmap from the buffer's current pixel data
        /// and transfer it to the main thread. No GPU→CPU readback — entry.data is always
        /// current after dispatch. The returned ImageBitmap can be drawn directly via
        /// CanvasRenderingContext2D.DrawImage without any intermediate WebGL context.
        /// </summary>
        /// <summary>
        /// Sends a blitBuffer message to the worker, then — synchronously inside the
        /// message handler callback (before any JS event loop turn) — invokes
        /// <paramref name="draw"/> with the resulting <see cref="ImageBitmap"/>.
        /// This mirrors WebGPU's synchronous DrawImage pattern so the canvas cannot
        /// be cleared between the blit and the draw.
        /// </summary>
        public async Task BlitAndDrawAsync(WebGLMemoryBuffer memBuffer, int width, int height,
            Action<ImageBitmap> draw)
        {
            EnsureBufferInWorker(memBuffer, memBuffer.GlslType);

            await DrainPendingWorkAsync();

            var requestId = Interlocked.Increment(ref _nextBlitRequestId);
            var tcs = new TaskCompletionSource();
            _pendingBlits[requestId] = new PendingBlit(tcs, draw);

            _glWorker!.PostMessage(new GLWorkerBlitMessage
            {
                bufferId = memBuffer.WorkerBufferId,
                width = width,
                height = height,
                requestId = requestId
            });

            await tcs.Task;
        }

        #endregion

        #region Kernel Execution

        /// <summary>
        /// Executes a WebGL2 kernel by dispatching to the dedicated GL worker.
        /// This is fire-and-forget — actual GL work happens on the worker thread.
        /// Buffers are GPU-resident in the worker; no ArrayBuffer transfers per dispatch.
        /// Completion is tracked via PendingWorkTasks, awaited by SynchronizeAsync.
        /// </summary>
        public static void RunKernel(Kernel kernel, AcceleratorStream stream, object dimension, object[] args)
        {
            var webGlAccel = (WebGLAccelerator)kernel.Accelerator;
            if (webGlAccel.IsContextLost)
                throw new InvalidOperationException("WebGL context has been lost and cannot accept commands.");

            var webGlKernel = (WebGLKernel)kernel;
            var compiledKernel = webGlKernel.CompiledKernel;


            // Determine dispatch size
            int totalVertices = 1;
            int dimX = 1, dimY = 1, dimZ = 1;

            // Grid (in groups) and group (in threads) sizes for Grid.Idx / Group.Idx / Grid.Dim / Group.Dim: the shader
            // decodes gl_VertexID as groupLinear * groupSize + localLinear, X fastest (GLSLCodeGenerator device
            // constants). An Index1D/2D/3D launch is a grid of one-thread groups, the extent in groups. Until 2026-12-01
            // only groupDimX / gridDimX / gridDimY were sent and an IndexND launch kept a 1x1 grid: a 2D or 3D group
            // read wrong indices, and Grid.GlobalIndex was 0 in every thread of an implicitly grouped launch.
            int groupDimX = 1, groupDimY = 1, groupDimZ = 1, gridDimX = 1, gridDimY = 1, gridDimZ = 1;

            if (dimension is KernelConfig config)
            {
                dimX = config.GridDim.X * config.GroupDim.X;
                dimY = config.GridDim.Y * config.GroupDim.Y;
                dimZ = config.GridDim.Z * config.GroupDim.Z;
                totalVertices = dimX * dimY * dimZ;
                groupDimX = config.GroupDim.X;
                groupDimY = config.GroupDim.Y;
                groupDimZ = config.GroupDim.Z;
                gridDimX = config.GridDim.X;
                gridDimY = config.GridDim.Y;
                gridDimZ = config.GridDim.Z;
            }
            else
            {
                if (dimension is Index1D i1) { dimX = i1.X; totalVertices = dimX; }
                else if (dimension is Index2D i2) { dimX = i2.X; dimY = i2.Y; totalVertices = dimX * dimY; }
                else if (dimension is Index3D i3) { dimX = i3.X; dimY = i3.Y; dimZ = i3.Z; totalVertices = dimX * dimY * dimZ; }
                else if (dimension is LongIndex1D l1) { dimX = (int)l1.X; totalVertices = dimX; }
                else if (dimension is LongIndex2D l2) { dimX = (int)l2.X; dimY = (int)l2.Y; totalVertices = dimX * dimY; }
                else if (dimension is LongIndex3D l3) { dimX = (int)l3.X; dimY = (int)l3.Y; dimZ = (int)l3.Z; totalVertices = dimX * dimY * dimZ; }
                gridDimX = dimX; gridDimY = dimY; gridDimZ = dimZ;
            }

            // Shared memory, Group.Barrier and Group.Broadcast are exact in a one-thread group (WebGLCompiledKernel.GroupFeatures)
            // and cannot run in a larger one: no thread of a WebGL dispatch sees another's writes. Until 2026-12-01 such a
            // launch ran, each thread with its own copy of the "shared" array and no barrier (silent wrong results).
            int groupSize = groupDimX * groupDimY * groupDimZ;
            if (groupSize > 1 && compiledKernel.GroupFeatures.Count > 0)
                throw new SpawnDev.ILGPU.UnsupportedKernelFeatureException(
                    feature: compiledKernel.GroupFeatures[0],
                    backend: AcceleratorType.WebGL,
                    remediation: $"The kernel uses {string.Join(", ", compiledKernel.GroupFeatures)}, which WebGL runs only " +
                        $"in groups of one thread (this launch has {groupSize}: {groupDimX}x{groupDimY}x{groupDimZ}). WebGL2 " +
                        "Transform-Feedback vertex shaders have no shared memory or barriers: no thread can see another's " +
                        "writes during a dispatch. Launch it with one-thread groups, or use WebGPU, Wasm, or a desktop backend; " +
                        "consumers can declare RequiresSharedMemory / RequiresBarriers = true on AcceleratorRequirements to " +
                        "filter WebGL at selection time.");

            if (VerboseLogging) Log($"[WebGL-Debug] Dispatch: {totalVertices} vertices (dim={dimX}x{dimY}x{dimZ})");

            // Marshal arguments — now returns buffer_ref params, no ArrayBuffer transfers
            var (jsParams, strideMap, outputs) = MarshalArguments(compiledKernel, args, webGlAccel);


            // Stable per-kernel program id for the glWorker program cache (programCache[programId]).
            // MUST NOT be GLSLSource.GetHashCode(): a non-unique string hash would let two distinct
            // shaders collide on one cache slot → worker runs the WRONG compiled program → silent wrong
            // output (same bug class as the Wasm kernelId). Uses the compiled kernel's monotonic ProgramId.
            var programId = compiledKernel.ProgramId;

            // The source (hundreds of KB for a big kernel) and the varying names go with the program's first dispatch
            // only; the worker keeps them by programId. Sending them every launch marshalled the whole GLSL per dispatch.
            bool sendProgram = webGlAccel._programsSentToWorker.Add(programId);
            var varyingNames = sendProgram
                ? compiledKernel.OutputVaryings.Select(o => o.VaryingName).ToArray()
                : null;

            // Assign unique dispatch ID for response correlation
            var dispatchId = Interlocked.Increment(ref webGlAccel._nextDispatchId);

            // Build dispatch message — no ArrayBuffer transfers needed
            var dispatchMsg = new GLWorkerDispatchMessage
            {
                dispatchId = dispatchId,
                programId = programId,
                kernelName = sendProgram || DebugDispatchCanary ? compiledKernel.EntryPoint?.Name : null,
                source = sendProgram ? compiledKernel.GLSLSource : null,
                varyingNames = varyingNames,
                totalVertices = totalVertices,
                dimX = dimX,
                dimY = dimY,
                dimZ = dimZ,
                groupDimX = groupDimX,
                groupDimY = groupDimY,
                groupDimZ = groupDimZ,
                gridDimX = gridDimX,
                gridDimY = gridDimY,
                gridDimZ = gridDimZ,
                @params = jsParams.ToArray(),
                strides = strideMap,
                outputs = outputs.ToArray()
            };

            // Track this dispatch via TCS
            var tcs = new TaskCompletionSource();
            var pending = new PendingDispatch { Tcs = tcs };
            webGlAccel._pendingDispatches[dispatchId] = pending;


            // No transfer list — all data is GPU-resident in the worker
            webGlAccel._glWorker!.PostMessage(dispatchMsg);
            webGlAccel.PendingWorkTasks.Add(tcs.Task);
        }

        /// <summary>
        /// Handles all worker response messages (dispatch completion and readback results).
        /// </summary>
        private void HandleWorkerResponse(MessageEvent msg)
        {
            try
            {
                using var data = msg.GetData<SpawnJSObject>();

                // Check if this is a readback result
                var msgType = data.JSRef!.Get<string?>("type");
                if (msgType == "readbackResult")
                {
                    HandleReadbackResponse(data);
                    return;
                }

                if (msgType == "blitResult")
                {
                    HandleBlitResponse(data);
                    return;
                }

                if (msgType == "contextlost")
                {
                    IsContextLost = true;
                    if (VerboseLogging) Log("[WebGL] Context lost");
                    ContextLost?.Invoke("WebGL context lost");
                    return;
                }

                if (msgType == "contextrestored")
                {
                    IsContextLost = false;
                    // the worker dropped its programs (they belonged to the lost context): send sources again
                    _programsSentToWorker.Clear();
                    if (VerboseLogging) Log("[WebGL] Context restored");
                    return;
                }

                // Otherwise it's a dispatch completion
                var dispatchId = data.JSRef!.Get<int>("dispatchId");

                if (!_pendingDispatches.TryRemove(dispatchId, out var pending))
                {
                    if (VerboseLogging) Log($"[WebGL] Warning: received response for unknown dispatchId {dispatchId}");
                    return;
                }

                var done = data.JSRef!.Get<bool>("done");

                if (!done)
                {
                    var errorMsg = data.JSRef!.Get<string?>("error") ?? "Unknown GL worker error";
                    pending.Tcs.TrySetException(new Exception($"[WebGL] GL Worker error: {errorMsg}"));
                    return;
                }

                pending.Tcs.TrySetResult();
            }
            catch (Exception ex)
            {
                if (VerboseLogging) Log($"[WebGL] Error processing worker response: {ex.Message}");
            }
        }

        /// <summary>
        /// Handles a blitResult response from the GL worker, resolving the pending ImageBitmap TCS.
        /// </summary>
        private void HandleBlitResponse(SpawnJSObject data)
        {
            var requestId = data.JSRef!.Get<int>("requestId");
            if (!_pendingBlits.TryRemove(requestId, out var blit))
            {
                if (VerboseLogging) Log($"[WebGL] Warning: received blitResult for unknown requestId {requestId}");
                return;
            }

            var error = data.JSRef!.Get<string?>("error");
            if (error != null)
            {
                blit.Tcs.TrySetException(new Exception($"[WebGL] Blit error: {error}"));
                return;
            }

            // Draw synchronously here, before any await continuation can resume.
            // This mirrors WebGPU's synchronous DrawImage so no Blazor re-render can
            // clear the canvas between the blit and the draw.
            using var bitmap = data.JSRef!.Get<ImageBitmap>("bitmap");
            blit.Draw?.Invoke(bitmap);
            blit.Tcs.TrySetResult();
        }

        /// <summary>
        /// Handles a readback response from the GL worker.
        /// </summary>
        private void HandleReadbackResponse(SpawnJSObject data)
        {
            var requestId = data.JSRef!.Get<int>("requestId");
            if (!_pendingReadbacks.TryRemove(requestId, out var pending))
            {
                if (VerboseLogging) Log($"[WebGL] Warning: received readback for unknown requestId {requestId}");
                return;
            }

            var error = data.JSRef!.Get<string?>("error");
            if (error != null)
            {
                pending.Tcs.TrySetException(new Exception($"[WebGL] Readback error: {error}"));
                return;
            }

            // Get the transferred ArrayBuffer (take ownership)
            var resultBuffer = data.JSRef!.Get<ArrayBuffer>("buffer");
            pending.Tcs.TrySetResult(resultBuffer);
        }

        /// <summary>
        /// Tracks a pending dispatch to the GL worker.
        /// </summary>
        private class PendingDispatch
        {
            public TaskCompletionSource Tcs { get; set; } = null!;
        }

        /// <summary>
        /// Tracks a pending readback request.
        /// </summary>
        private class PendingReadback
        {
            public TaskCompletionSource<ArrayBuffer> Tcs { get; set; } = null!;
            public WebGLMemoryBuffer MemoryBuffer { get; set; } = null!;
        }

        /// <summary>
        /// Marshals kernel arguments into JS-compatible parameter descriptors.
        /// Buffer arguments are sent as buffer_ref (referencing GPU-resident buffers in the worker).
        /// Returns (jsParams, strideMap, outputDescriptors).
        /// </summary>
        [UnconditionalSuppressMessage("Trimming", "IL2075", Justification = global::ILGPU.Util.TrimmingAnnotations.StructureLayout)]
        private static (List<object> jsParams, Dictionary<int, int[]> strides, List<object> outputs)
            MarshalArguments(WebGLCompiledKernel compiledKernel, object[] args, WebGLAccelerator webGlAccel)
        {
            var jsParams = new List<object>();
            var strideMap = new Dictionary<int, int[]>();

            // glslParamOffset must mirror GLSLKernelFunctionGenerator.KernelParamOffset:
            //   - Auto-grouped (Index1D/2D/3D + ...): 1 — IR param 0 is the implicit thread index
            //   - Explicit-launch (LoadStreamKernel<TParam>) with non-Index first arg: 0
            //   - Explicit-launch with Index1D/2D/3D first arg: 1
            //   - IndexType.None: 0
            // Without this alignment, the host's args[0] maps to a different GLSL binding than
            // the kernel expects, leaving body-struct field bindings unfilled (texelFetch returns
            // zero) — Tests23_RegisterHeavyBody_ExplicitOneByOne_NoLaunchFailure regression.
            // An explicit launch passes EVERY kernel parameter in args, the Index1D/2D/3D one included, while the generator
            // gives that parameter no binding (it is the thread index): skip args[0] there (argSkip), as WebGPU does
            // (runtimeIndexSkip). This shifted every argument up one binding instead, so a LoadStreamKernel<Index1D, ...>
            // kernel bound its first view to the second view's slot and its stores never landed (all zeros, no error:
            // GridGroupDimensionTest, the first such kernel without shared memory to run on WebGL, 2026-12-01).
            int glslParamOffset = 1;
            int argSkip = 0;
            var ep = compiledKernel.EntryPoint;
            if (ep.IndexType == IndexType.None)
            {
                glslParamOffset = 0;
            }
            else if (ep.IndexType == IndexType.KernelConfig)
            {
                glslParamOffset = 0;
                if (ep.Parameters.Count > 0)
                {
                    var first = ep.Parameters[0];
                    argSkip = (first == typeof(Index1D) || first == typeof(Index2D) || first == typeof(Index3D)) ? 1 : 0;
                }
            }

            // The skipped Index argument is still an argument: its components go to u_param0_f{c} (synthetic parameter
            // index 1000 + c, which glWorker.js resolves to that name). The generator bound it to the thread index's
            // variable until 2026-12-01 (GLSLKernelFunctionGenerator.ExplicitIndexComponents).
            if (argSkip == 1 && args.Length > 0)
            {
                int[]? components = args[0] switch
                {
                    Index1D e1 => new[] { e1.X },
                    Index2D e2 => new[] { e2.X, e2.Y },
                    Index3D e3 => new[] { e3.X, e3.Y, e3.Z },
                    _ => null
                };
                if (components != null)
                    for (int c = 0; c < components.Length; c++)
                        jsParams.Add(new GLParamScalar
                        {
                            paramIndex = 1000 + c,
                            scalarType = "int",
                            value = EncodeUniformScalarValue(components[c], "int")
                        });
            }

            for (int pIdx = argSkip; pIdx < args.Length; pIdx++)
            {
                int glslParamIndex = pIdx + glslParamOffset;
                var arg = args[pIdx];

                // Body struct argument — decompose into per-field buffer_ref entries.
                // Detected by checking the compiled kernel's BodyStructManifest for the
                // current GLSL param index. Walks the user struct's fields via
                // reflection in IR-field order (which matches C# declaration order for
                // value types) and emits one buffer_ref per ArrayView field with a
                // synthetic paramIndex = (glslParamIndex + 1) * 1000 + fieldIdx.
                if (arg != null && compiledKernel.BodyStructManifest.Count > 0
                    && compiledKernel.BodyStructManifest.Any(e => e.ParamIndex == glslParamIndex))
                {
                    EmitBodyStructDispatch(arg, glslParamIndex, compiledKernel, webGlAccel, jsParams);
                    continue;
                }

                IArrayView? arrayView = arg as IArrayView;

                if (arrayView == null && arg != null)
                {
                    var refCache = GetOrCreateReflectionCache(arg.GetType());
                    if (refCache.BaseViewProperty != null)
                        arrayView = refCache.BaseViewProperty.GetValue(arg) as IArrayView;

                    // ILGPU's IR unwraps single-field structs whose only field is an
                    // ArrayView — `struct { ArrayView<T> S0 }` becomes `ArrayView<T>`
                    // at the IR level. Mirror that here: if the struct has exactly
                    // one IArrayView field, treat it as that field's view. Without
                    // this, the host passes the struct value (via FlattenStructFields
                    // for uniforms) but the GLSL kernel expects a single sampler
                    // binding for the unwrapped view, leaving the buffer unbound and
                    // texelFetch returning zero. Surfaced 2026-05-05 by
                    // Tests23_OnlyShortBodyStruct (single `ArrayView<short>` body field).
                    if (arrayView == null && arg.GetType().IsValueType && !arg.GetType().IsPrimitive)
                    {
                        var fields = arg.GetType().GetFields(
                            BindingFlags.Public | BindingFlags.Instance);
                        IArrayView? singleViewField = null;
                        int viewFieldCount = 0;
                        foreach (var f in fields)
                        {
                            var fv = f.GetValue(arg);
                            if (fv is IArrayView fva)
                            {
                                singleViewField = fva;
                                viewFieldCount++;
                                if (viewFieldCount > 1) break;
                            }
                            else if (fv != null)
                            {
                                var fvRc = GetOrCreateReflectionCache(f.FieldType);
                                if (fvRc.BaseViewProperty != null
                                    && fvRc.BaseViewProperty.GetValue(fv) is IArrayView fvbv)
                                {
                                    singleViewField = fvbv;
                                    viewFieldCount++;
                                    if (viewFieldCount > 1) break;
                                }
                            }
                        }
                        if (viewFieldCount == 1)
                            arrayView = singleViewField;
                    }
                }

                if (arrayView != null)
                {
                    // Buffer argument — use GPU-resident buffer reference
                    var contiguous = arrayView as IContiguousArrayView;
                    if (contiguous == null)
                    {
                        var viewRefCache = GetOrCreateReflectionCache(arrayView.GetType());
                        contiguous = (viewRefCache.BaseViewProperty != null ? viewRefCache.BaseViewProperty.GetValue(arrayView) : arrayView) as IContiguousArrayView;
                    }

                    if (contiguous == null)
                        throw new Exception($"Argument {pIdx} is not a contiguous buffer");

                    var memBuffer = contiguous.Buffer as WebGLMemoryBuffer;
                    if (memBuffer == null)
                        throw new Exception($"Argument {pIdx} has no WebGL memory buffer");

                    var elementSize = contiguous.ElementSize;
                    var length = (int)contiguous.Length;

                    // Get GLSL type from parameter binding
                    var binding = compiledKernel.ParameterBindings
                        .FirstOrDefault(b => b.ParamIndex == glslParamIndex && b.Kind == KernelParamKind.Buffer);
                    string bufferGlslType = binding.GlslType ?? "float";

                    // Ensure buffer is allocated and uploaded in the worker
                    webGlAccel.EnsureBufferInWorker(memBuffer, bufferGlslType);

                    // Send buffer reference with SubView element offset
                    // When a SubView starts at a non-zero index within the parent buffer,
                    // the shader must add this offset to all texelFetch indices.
                    int elementOffset = (int)contiguous.Index;
                    jsParams.Add(new GLParamBufferRef
                    {
                        bufferId = memBuffer.WorkerBufferId,
                        paramIndex = glslParamIndex,
                        elementCount = length,
                        elementOffset = elementOffset
                    });

                    // Extract stride dimensions for multi-dim views
                    if (arg != null)
                    {
                        int[] dims = ExtractViewDimensions(arg, arg.GetType());
                        if (dims.Length >= 2)
                        {
                            strideMap[glslParamIndex] = dims;
                        }
                    }
                }
                else
                {
                    // Scalar argument (unchanged)
                    if (arg is double dVal && webGlAccel.Backend.EnableF64Emulation)
                    {
                        var bits = BitConverter.DoubleToUInt64Bits(dVal);
                        jsParams.Add(new GLParamScalarEmu64
                        {
                            paramIndex = glslParamIndex,
                            lo = (uint)(bits & 0xFFFFFFFF),
                            hi = (uint)(bits >> 32)
                        });
                    }
                    else if ((arg is long || arg is ulong) && webGlAccel.Backend.EnableI64Emulation)
                    {
                        // ulong too: the kernel declares an unsigned 64-bit scalar as the same emulated pair. It fell
                        // to the 32-bit uniform path below and arrived with its low word 0 (found 2026-10-01 by
                        // ScalarPacking_AllKinds_VerifiedAgainstLegacy).
                        var bits = arg is long lVal ? (ulong)lVal : (ulong)arg;
                        jsParams.Add(new GLParamScalarEmu64
                        {
                            paramIndex = glslParamIndex,
                            lo = (uint)(bits & 0xFFFFFFFF),
                            hi = (uint)(bits >> 32)
                        });
                    }
                    else
                    {
                        // Determine scalar type from C# runtime type first.
                        // ILGPU IR maps all integer types to BasicValueType.Int32/Int64,
                        // so GLSL declares them as int/uint. Map all C# integer types here.
                        string scalarType = arg switch
                        {
                            int => "int",
                            uint => "uint",
                            float => "float",
                            double => "double",
                            // Half/bf16 map to GLSL `float` (emulated). Without these a by-value Half/bf16
                            // scalar param fell to `_ => null` → the uniform was never sent → arrived as 0.
                            // The arg-switch + EncodeUniformScalarValue below widen the value to f32.
                            global::ILGPU.Half => "float",
                            global::ILGPU.BFloat16 => "float",
                            // FP8 (Float8E4M3/E5M2) + FP4 (Float4E2M1) scalars map to GLSL `float` (emulated,
                            // same f32-register model as Half/bf16 - the scalar param is declared `float`).
                            // Without these the by-value scalar fell to `_ => null` and arrived as 0.
                            global::ILGPU.Float8E4M3 => "float",
                            global::ILGPU.Float8E5M2 => "float",
                            global::ILGPU.Float4E2M1 => "float",
                            bool => "bool",
                            byte => "int",
                            sbyte => "int",
                            short => "int",
                            ushort => "int",
                            long => "int",
                            ulong => "uint",
                            _ => null
                        };

                        // For primitive integer scalars, override with the GLSL type from the compiled kernel.
                        // ILGPU IR uses BasicValueType.Int32 for both int and uint, so the GLSL codegen
                        // declares all 32-bit integer scalars as 'int'. We must match this when choosing
                        // between gl.uniform1i/uniform1ui — a mismatch causes GL_INVALID_OPERATION.
                        if (scalarType == "int" || scalarType == "uint")
                        {
                            var scalarBinding = compiledKernel.ParameterBindings
                                .FirstOrDefault(b => b.ParamIndex == glslParamIndex && b.Kind == KernelParamKind.Scalar);
                            if (scalarBinding.Kind == KernelParamKind.Scalar && scalarBinding.GlslType != null)
                                scalarType = scalarBinding.GlslType;
                        }

                        if (scalarType != null)
                        {
                            // When the GLSL type is 'int' but the C# value is uint,
                            // reinterpret the bits as int to match the uniform type.
                            object value = arg switch
                            {
                                int iVal => scalarType == "uint" ? (object)(uint)iVal : iVal,
                                uint uiVal => scalarType == "int" ? (object)(int)uiVal : uiVal,
                                float fVal => fVal,
                                double dValFb => (float)dValFb,
                                // Half/bf16 map to GLSL `float` (emulated). Widen via the explicit float
                                // operator (lossless) so the f32-bits uniform path delivers the value; a
                                // by-value Half/bf16 scalar param (scale/bias) otherwise hit the throw /
                                // arrived as 0.
                                global::ILGPU.Half hVal => (float)hVal,
                                global::ILGPU.BFloat16 bfVal => (float)bfVal,
                                // FP8/FP4 scalars: widen to f32 (lossless) so the float-uniform path
                                // delivers the value; the GLSL scalar param is declared `float`.
                                global::ILGPU.Float8E4M3 e4Val => (float)e4Val,
                                global::ILGPU.Float8E5M2 e5Val => (float)e5Val,
                                global::ILGPU.Float4E2M1 fp4Val => (float)fp4Val,
                                bool blVal => blVal ? 1 : 0,
                                byte bVal => (int)bVal,
                                sbyte sbVal => (int)sbVal,
                                short sVal => (int)sVal,
                                ushort usVal => (int)usVal,
                                long lValFb => (int)lValFb,
                                ulong ulVal => scalarType == "int" ? (object)(int)(uint)ulVal : (uint)ulVal,
                                _ => throw new NotSupportedException($"Unsupported scalar: {arg?.GetType()}")
                            };

                            jsParams.Add(new GLParamScalar
                            {
                                paramIndex = glslParamIndex,
                                scalarType = scalarType,
                                value = EncodeUniformScalarValue(value, scalarType)
                            });
                        }
                        else if (arg != null && arg.GetType().IsDefined(
                            typeof(System.Runtime.CompilerServices.CompilerGeneratedAttribute), false))
                        {
                            // Display class (capturing lambda captures).
                            // Extract field values and pass as scalar/struct
                            // depending on field count.
                            var captFields = arg.GetType().GetFields(
                                System.Reflection.BindingFlags.Instance |
                                System.Reflection.BindingFlags.Public |
                                System.Reflection.BindingFlags.NonPublic);
                            if (captFields.Length == 1
                                && captFields[0].FieldType.IsPrimitive)
                            {
                                // Single primitive capture: IR collapses
                                // to a scalar. Pass as scalar uniform.
                                // Use GLSL type from compiled kernel to match uniform declaration.
                                var fieldVal = captFields[0].GetValue(arg);
                                var captBinding = compiledKernel.ParameterBindings
                                    .FirstOrDefault(b => b.ParamIndex == glslParamIndex && b.Kind == KernelParamKind.Scalar);
                                string? captGlslType = captBinding.Kind == KernelParamKind.Scalar ? captBinding.GlslType : null;
                                string st = captGlslType ?? fieldVal switch
                                {
                                    int => "int",
                                    uint => "uint",
                                    float => "float",
                                    double => "float",
                                    byte or sbyte or short or ushort => "int",
                                    long => "int",
                                    ulong => "uint",
                                    _ => "int"
                                };
                                object vl = fieldVal switch
                                {
                                    int iv => st == "uint" ? (object)(uint)iv : iv,
                                    uint uv => st == "int" ? (object)(int)uv : uv,
                                    float fvl => fvl,
                                    double dvl => (float)dvl,
                                    bool bvl => bvl ? 1 : 0,
                                    byte bvl2 => (int)bvl2,
                                    sbyte sbvl => (int)sbvl,
                                    short svl => (int)svl,
                                    ushort usvl => (int)usvl,
                                    long lvl => (int)lvl,
                                    ulong ulvl => st == "int" ? (object)(int)(uint)ulvl : (uint)ulvl,
                                    _ => fieldVal ?? 0
                                };
                                jsParams.Add(new GLParamScalar
                                {
                                    paramIndex = glslParamIndex,
                                    scalarType = st,
                                    value = EncodeUniformScalarValue(vl, st)
                                });
                            }
                            else
                            {
                                // Multi-field capture: IR keeps as struct.
                                var flatFields = new List<object>();
                                FlattenStructFieldsForUniform(arg, "", flatFields);
                                jsParams.Add(new GLParamStruct
                                {
                                    paramIndex = glslParamIndex,
                                    fields = flatFields.ToArray()
                                });
                            }
                        }
                        else if (arg != null && arg.GetType().IsValueType && !arg.GetType().IsEnum)
                        {
                            var flatFields = new List<object>();
                            FlattenStructFieldsForUniform(arg, "", flatFields);
                            jsParams.Add(new GLParamStruct
                            {
                                paramIndex = glslParamIndex,
                                fields = flatFields.ToArray()
                            });
                        }
                        else
                        {
                            throw new NotSupportedException($"Unsupported scalar argument type: {arg?.GetType()}");
                        }
                    }
                }
            }

            // Build output varying descriptors — reference bufferIds instead of argIndex.
            // For body-struct output view fields, the OutputVaryingInfo's ParamIndex is
            // a synthetic encoding (paramIdx+1)*1000 + irFieldIdx — look up the manifest
            // entry to get the C# field index for reflection (IR + C# indices diverge
            // when ArrayView1D wrappers expand into multiple IR fields).
            var outputs = new List<object>();
            var outputVaryings = compiledKernel.OutputVaryings;
            var manifest = compiledKernel.BodyStructManifest;
            for (int outIdx = 0; outIdx < outputVaryings.Count; outIdx++)
            {
                var outputInfo = outputVaryings[outIdx];
                if (outputInfo.IsStoreMeta) continue; // a store group's base / mask word, read through the outputs
                int paramIndexEffective = outputInfo.ParamIndex;
                int bodyStructClrFieldIdx = -1;
                if (paramIndexEffective >= 1000)
                {
                    var manifestEntry = manifest.FirstOrDefault(e => e.SyntheticParamIndex == paramIndexEffective);
                    if (manifestEntry != null)
                    {
                        bodyStructClrFieldIdx = manifestEntry.ClrFieldIndex;
                        paramIndexEffective = manifestEntry.ParamIndex;
                    }
                }
                var argsIdx = paramIndexEffective - glslParamOffset;

                if (argsIdx >= 0 && argsIdx < args.Length)
                {
                    var arg = args[argsIdx];
                    IArrayView? arrView = arg as IArrayView;
                    if (arrView == null && arg != null && bodyStructClrFieldIdx >= 0)
                    {
                        // Body-struct output view field — extract via reflection on
                        // the user's struct value using the C# field index.
                        var bsFields = FlattenedStructLeaves(arg.GetType());
                        if (bodyStructClrFieldIdx < bsFields.Count)
                        {
                            var fieldValue = bsFields[bodyStructClrFieldIdx].GetValue(arg);
                            arrView = fieldValue as IArrayView;
                            if (arrView == null && fieldValue != null)
                            {
                                var rc = GetOrCreateReflectionCache(bsFields[bodyStructClrFieldIdx].Field.FieldType);
                                if (rc.BaseViewProperty != null)
                                    arrView = rc.BaseViewProperty.GetValue(fieldValue) as IArrayView;
                            }
                        }
                    }
                    if (arrView == null && arg != null)
                    {
                        var refCache = GetOrCreateReflectionCache(arg.GetType());
                        if (refCache.BaseViewProperty != null)
                            arrView = refCache.BaseViewProperty.GetValue(arg) as IArrayView;
                    }
                    // a struct whose only view field the IR unwrapped to that view (as the input binding above does): writes through it
                    // were dropped here, with no error (2026-12-18, ReadOnlyBuffers_EveryWriteReachesTheHost)
                    if (arrView == null && arg != null && arg.GetType().IsValueType && !arg.GetType().IsPrimitive)
                        arrView = SingleViewField(arg);
                    if (arrView == null)
                        throw new InvalidOperationException(
                            $"WebGL: kernel output '{outputInfo.VaryingName}' (parameter {paramIndexEffective}) found no buffer in argument {argsIdx} " +
                            $"({arg?.GetType().Name ?? "null"}); its writes would be lost.");

                    if (arrView != null)
                    {
                        var contiguous = arrView as IContiguousArrayView;
                        if (contiguous == null)
                        {
                            var viewRefCache = GetOrCreateReflectionCache(arrView.GetType());
                            contiguous = (viewRefCache.BaseViewProperty != null ? viewRefCache.BaseViewProperty.GetValue(arrView) : arrView) as IContiguousArrayView;
                        }

                        if (contiguous?.Buffer is WebGLMemoryBuffer webGlMem)
                        {
                            // Detect sub-word element types for TF packing
                            int subWordElementSize = 0;
                            if (contiguous.ElementSize < 4)
                                subWordElementSize = contiguous.ElementSize;

                            outputs.Add(new GLOutputEntry
                            {
                                bufferId = webGlMem.WorkerBufferId,
                                paramIndex = outputInfo.ParamIndex,
                                outputIndex = outputInfo.OutputIndex,
                                varyingName = outputInfo.VaryingName,
                                isEmulated = outputInfo.IsEmulated,
                                emulatedSuffix = outputInfo.EmulatedSuffix ?? "",
                                fieldIndex = outputInfo.FieldIndex,
                                storeSlot = outputInfo.StoreSlot,
                                storeCount = outputInfo.StoreCount,
                                isAtomicVote = outputInfo.IsAtomicVote,
                                fieldByteOffset = outputInfo.FieldByteOffset,
                                fieldByteSize = outputInfo.FieldByteSize,
                                structByteSize = outputInfo.StructByteSize,
                                writeByteOffset = (int)(contiguous.Index * contiguous.ElementSize),
                                writeLengthBytes = (int)contiguous.LengthInBytes,
                                subWordElementSize = subWordElementSize,
                                siteConst = outputInfo.SiteConst,
                                baseIndex = outputInfo.BaseOutputIndex,
                                maskIndex = outputInfo.MaskOutputIndex,
                                maskBit = outputInfo.MaskBit,
                            });
                        }
                    }
                }
            }

            return (jsParams, strideMap, outputs);
        }

        /// <summary>The view of a struct that holds exactly one (the IR unwraps such a struct to it), else null.</summary>
        [UnconditionalSuppressMessage("Trimming", "IL2075", Justification = global::ILGPU.Util.TrimmingAnnotations.StructureLayout)]
        private static IArrayView? SingleViewField(object arg)
        {
            IArrayView? single = null;
            int count = 0;
            foreach (var f in arg.GetType().GetFields(BindingFlags.Public | BindingFlags.Instance))
            {
                var fv = f.GetValue(arg);
                IArrayView? view = fv as IArrayView;
                if (view == null && fv != null)
                {
                    var rc = GetOrCreateReflectionCache(f.FieldType);
                    if (rc.BaseViewProperty != null) view = rc.BaseViewProperty.GetValue(fv) as IArrayView;
                }
                if (view != null) { single = view; if (++count > 1) return null; }
            }
            return single;
        }

        // ReceiveTransferredBuffers removed — no longer needed with GPU-resident buffers.
        // Data stays in the worker; readback happens only via ReadbackAndGetUint8ArrayAsync.

        #endregion

        #region Abstract Method Implementations

        /// <summary>Allocates a <see cref="WebGLMemoryBuffer"/>.</summary>
        /// <param name="length">Number of elements.</param>
        /// <param name="elementSize">Element size in bytes.</param>
        /// <param name="bitsPerElement">Bits per element for packed sub-byte types, or 0.</param>
        /// <returns>The new buffer.</returns>
        protected override MemoryBuffer AllocateRawInternal(long length, int elementSize, int bitsPerElement) =>
            new WebGLMemoryBuffer(this, length, elementSize, bitsPerElement);

        /// <summary>Creates a WebGL accelerator stream.</summary>
        /// <returns>The new stream.</returns>
        protected override AcceleratorStream CreateStreamInternal() => new WebGLStream(this);

        /// <summary>
        /// Always throws: synchronous <c>Synchronize()</c> is desktop-only. Use <see cref="SynchronizeAsync()"/>.
        /// </summary>
        /// <exception cref="NotSupportedException">Always.</exception>
        protected override void SynchronizeInternal() =>
            // Synchronous Synchronize() is DESKTOP-ONLY. On WebGL (browser, worker-offloaded) the
            // dispatches run async on the GL worker and cannot be block-waited; the old no-op
            // silently returned before the work finished. Throw so the misuse is loud — use
            // `await SynchronizeAsync()` (real worker-dispatch drain).
            throw new NotSupportedException(
                "Synchronous Synchronize() is desktop-only (CPU/CUDA/OpenCL). On WebGL use " +
                "`await SynchronizeAsync()` — browser backends are async-only at the GPU boundary.");

        /// <summary>
        /// True: on WebGL a device-to-device copy is DEFERRED - ordered after the kernels that produce the
        /// source, but not finished when the sync <c>CopyFrom</c>/<c>CopyTo</c> returns (the single browser thread
        /// cannot block). Sync device copies are correct here; <c>await CopyFromAsync(...)</c> is only an eager
        /// completion. See <see cref="Accelerator.RequiresAsyncDeviceCopy"/>.
        /// </summary>
        public override bool RequiresAsyncDeviceCopy => true;

        /// <summary>
        /// Real async drain. The synchronous <see cref="Accelerator.Synchronize"/> throws
        /// <see cref="NotSupportedException"/> on WebGL; this awaits all pending GL-worker dispatches.
        /// Overrides the core default so algorithm-layer async readback is correct.
        /// </summary>
        public override Task SynchronizeAsync() =>
            WebGLAcceleratorExtensions.SynchronizeAsync(this);

        /// <summary>No-op: WebGL has no per-thread context to bind.</summary>
        protected override void OnBind() { }
        /// <summary>No-op: WebGL has no per-thread context to unbind.</summary>
        protected override void OnUnbind() { }

        /// <summary>The worker listeners, kept so they can be detached. See where they are attached.</summary>
        private Action<SpawnDev.SpawnJS.JSObjects.MessageEvent>? _workerMessageHandler;
        private Action<SpawnDev.SpawnJS.JSObjects.Event>? _workerErrorHandler;

        /// <summary>Detaches the worker event listeners, terminates the GL worker and disposes the canvas.</summary>
        /// <param name="disposing">True when disposing managed resources.</param>
        protected override void DisposeAccelerator_SyncRoot(bool disposing)
        {
            if (disposing)
            {
                // ⚠️ DETACH FIRST. Every `+=` on an interop event needs an equal `-=`: the listener lives in
                // EventTarget's STATIC CallBackInfos, keyed by the delegate, and both of these close over
                // `this`. Terminating the worker does NOT remove them - the static dictionary outlives it,
                // so without this the accelerator and its Context stay reachable for the life of the page.
                if (_glWorker != null)
                {
                    try { if (_workerMessageHandler != null) _glWorker.OnMessage -= _workerMessageHandler; } catch { }
                    try { if (_workerErrorHandler != null) _glWorker.OnError -= _workerErrorHandler; } catch { }
                }
                _workerMessageHandler = null;
                _workerErrorHandler = null;

                // Terminate the GL worker
                _glWorker?.Terminate();
                _glWorker?.Dispose();
                _glWorker = null;
                _workerInitialized = false;

                Canvas?.Dispose();
            }
        }

        /// <summary>Accelerator extensions are not supported on WebGL; returns <c>default</c>.</summary>
        /// <typeparam name="TExtension">The extension type.</typeparam>
        /// <typeparam name="TExtensionProvider">The extension provider type.</typeparam>
        /// <param name="provider">The extension provider (unused).</param>
        /// <returns><c>default</c>.</returns>
        public override TExtension CreateExtension<TExtension, TExtensionProvider>(TExtensionProvider provider) => default;
        /// <summary>Page-locked host memory is not supported on WebGL.</summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="ptr">The pinned host pointer.</param>
        /// <param name="numElements">The number of elements.</param>
        /// <returns>Never returns.</returns>
        /// <exception cref="NotSupportedException">Always.</exception>
        protected override PageLockScope<T> CreatePageLockFromPinnedInternal<T>(IntPtr ptr, long numElements) => throw new NotSupportedException();
        /// <summary>Group size estimation is not meaningful on WebGL; reports a group size of 1 and returns 1.</summary>
        /// <param name="kernel">The kernel.</param>
        /// <param name="dynamicSharedMemorySize">Dynamic shared memory size in bytes (unused).</param>
        /// <param name="maxGridSize">Maximum grid size (unused).</param>
        /// <param name="groupSize">Receives 1.</param>
        /// <returns>1.</returns>
        protected override int EstimateGroupSizeInternal(Kernel kernel, int dynamicSharedMemorySize, int maxGridSize, out int groupSize) { groupSize = 1; return 1; }
        /// <summary>Group size estimation is not meaningful on WebGL; reports a group size of 1 and returns 1.</summary>
        /// <param name="kernel">The kernel.</param>
        /// <param name="computeSharedMemorySize">Shared memory size callback (unused).</param>
        /// <param name="maxGridSize">Maximum grid size (unused).</param>
        /// <param name="groupSize">Receives 1.</param>
        /// <returns>1.</returns>
        protected override int EstimateGroupSizeInternal(Kernel kernel, Func<int, int> computeSharedMemorySize, int maxGridSize, out int groupSize) { groupSize = 1; return 1; }
        /// <summary>Returns 1; occupancy estimation is not meaningful on WebGL.</summary>
        /// <param name="kernel">The kernel.</param>
        /// <param name="groupSize">The group size (unused).</param>
        /// <param name="dynamicSharedMemorySize">Dynamic shared memory size in bytes (unused).</param>
        /// <returns>1.</returns>
        protected override int EstimateMaxActiveGroupsPerMultiprocessorInternal(Kernel kernel, int groupSize, int dynamicSharedMemorySize) => 1;
        /// <summary>No-op: WebGL has no peer access.</summary>
        /// <param name="other">The other accelerator.</param>
        protected override void EnablePeerAccessInternal(Accelerator other) { }
        /// <summary>No-op: WebGL has no peer access.</summary>
        /// <param name="other">The other accelerator.</param>
        protected override void DisablePeerAccessInternal(Accelerator other) { }
        /// <summary>Always false: WebGL has no peer access.</summary>
        /// <param name="other">The other accelerator.</param>
        /// <returns>False.</returns>
        protected override bool CanAccessPeerInternal(Accelerator other) => false;

        /// <summary>
        /// Extracts [width, height] or [width, height, depth] dimensions from an ArrayView2D/3D argument.
        /// Used for setting stride uniforms in multi-dimensional view parameters.
        /// </summary>
        [DynamicDependency(nameof(global::SpawnDev.ILGPU.BrowserTrimRoots.ViewMembers), typeof(global::SpawnDev.ILGPU.BrowserTrimRoots))]
        [UnconditionalSuppressMessage("Trimming", "IL2070", Justification = global::ILGPU.Util.TrimmingAnnotations.RootedViewMembers)]
        [UnconditionalSuppressMessage("Trimming", "IL2075", Justification = global::ILGPU.Util.TrimmingAnnotations.RootedViewMembers)]
        private static int[] ExtractViewDimensions(object arg, Type argType)
        {
            var flags = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic;

            // Try Extent property first (gives the logical dimensions)
            var extentProp = argType.GetProperty("Extent", flags) ?? argType.GetProperty("IntExtent", flags);
            if (extentProp != null)
            {
                try
                {
                    var extent = extentProp.GetValue(arg);
                    if (extent != null)
                    {
                        var extType = extent.GetType();
                        int x = -1, y = -1, z = -1;

                        var fX = extType.GetField("X", flags);
                        if (fX != null) x = Convert.ToInt32(fX.GetValue(extent));
                        else { var pX = extType.GetProperty("X", flags); if (pX != null) x = Convert.ToInt32(pX.GetValue(extent)); }

                        var fY = extType.GetField("Y", flags);
                        if (fY != null) y = Convert.ToInt32(fY.GetValue(extent));
                        else { var pY = extType.GetProperty("Y", flags); if (pY != null) y = Convert.ToInt32(pY.GetValue(extent)); }

                        var fZ = extType.GetField("Z", flags);
                        if (fZ != null) z = Convert.ToInt32(fZ.GetValue(extent));
                        else { var pZ = extType.GetProperty("Z", flags); if (pZ != null) z = Convert.ToInt32(pZ.GetValue(extent)); }

                        if (x > 0 && y > 0 && z > 0) return new[] { x, y, z };
                        if (x > 0 && y > 0) return new[] { x, y };
                    }
                }
                catch { }
            }

            // Fallback: scan non-primitive fields/properties looking for struct with X, Y, Z
            foreach (var field in argType.GetFields(flags))
            {
                if (field.FieldType.IsPrimitive || field.FieldType.IsPointer) continue;
                try
                {
                    var val = field.GetValue(arg);
                    if (val == null) continue;
                    var t = val.GetType();
                    var xF = t.GetField("X", flags);
                    var yF = t.GetField("Y", flags);
                    if (xF != null && yF != null)
                    {
                        int x = Convert.ToInt32(xF.GetValue(val));
                        int y = Convert.ToInt32(yF.GetValue(val));
                        if (x > 0 && y > 0)
                        {
                            var zF = t.GetField("Z", flags);
                            if (zF != null)
                            {
                                int z = Convert.ToInt32(zF.GetValue(val));
                                if (z > 0) return new[] { x, y, z };
                            }
                            return new[] { x, y };
                        }
                    }
                }
                catch { }
            }

            return Array.Empty<int>();
        }

        private class WebGLStream : AcceleratorStream
        {
            public WebGLStream(Accelerator acc) : base(acc) { }
            protected override void DisposeAcceleratorObject(bool disposing) { }
            public override void Synchronize() =>
                throw new NotSupportedException(
                    "Synchronous Synchronize() is desktop-only on WebGL; use `await SynchronizeAsync()`.");
            // Flush (submit) is fire-and-forget and valid synchronously on WebGL: dispatch goes via
            // draw calls with no batched command encoder, so there is nothing to submit — a genuine
            // no-op. Only the WAIT (Synchronize) is async-only on browser.
            public override void Flush() { }
            // Host->device upload is a backing-array copy consumed synchronously, so the sync
            // CopyFromCPU completion is a no-op on WebGL — nothing in flight to wait for.
            protected override void EnsureHostCopyConsumed() { }
            public override Task SynchronizeAsync() =>
                WebGLAcceleratorExtensions.SynchronizeAsync((WebGLAccelerator)Accelerator);
            protected override global::ILGPU.Runtime.ProfilingMarker AddProfilingMarkerInternal() => throw new NotSupportedException();
        }


        /// <summary>
        /// Recursively flattens a struct value into leaf fields with sequential field_N naming.
        /// The GLSL type generator flattens nested structs into a single-level struct:
        /// NestedOuterStruct { NestedInnerStruct { A, B }, Value } becomes
        /// struct_X { int field_0; int field_1; float field_2; }
        /// So uniform paths must be: field_0, field_1, field_2 (NOT field_0.field_0 etc.)
        /// </summary>
        /// <summary>
        /// Encodes a scalar uniform value for the dispatch postMessage. float/double values are sent as
        /// their int32 BIT PATTERN (JSON-safe) instead of the raw number: the worker message is marshaled
        /// .NET→JS via System.Text.Json (RuntimeJsonSerializerOptions), which REJECTS float ±inf/NaN
        /// (SpecialNumberValuesNotSupported) - the silent WebGL-only failure for kernels with a ±inf/NaN
        /// scalar (e.g. ConstantOfShape(-inf)). glWorker.js reconstructs the exact float via a Float32Array
        /// view (`_bitsToFloat`), so ±inf/NaN round-trip bit-perfectly. int/uint scalars are returned
        /// unchanged (every int32/uint32 is valid JSON). WebGPU is unaffected (it packs scalars in a buffer).
        /// </summary>
        private static object EncodeUniformScalarValue(object? value, string scalarType)
        {
            if (scalarType == "float" || scalarType == "double")
            {
                float f = value switch
                {
                    float ff => ff,
                    double dd => (float)dd,
                    // Half/bf16 map to GLSL `float` (emulated, f32 arithmetic). They do NOT implement
                    // IConvertible, so Convert.ToSingle returned 0 -> a by-value Half/bf16 SCALAR param
                    // (scale/bias) arrived as 0. Widen via the explicit float operator (lossless: f16/bf16
                    // are exact f32 subsets) so the existing f32-bits uniform path delivers the value.
                    global::ILGPU.Half h => (float)h,
                    global::ILGPU.BFloat16 bf => (float)bf,
                    null => 0f,
                    _ => Convert.ToSingle(value)
                };
                return BitConverter.SingleToInt32Bits(f);
            }
            return value ?? 0;
        }

        private static void FlattenStructFieldsForUniform(object structValue, string prefix, List<object> results)
        {
            // Ignore the prefix parameter — we use a sequential counter instead
            int fieldCounter = 0;
            FlattenStructFieldsForUniformRecursive(structValue, results, ref fieldCounter);
        }

        /// <summary>
        /// Recursively extracts leaf primitive fields from a struct, assigning sequential field_N names.
        /// </summary>
        [UnconditionalSuppressMessage("Trimming", "IL2075", Justification = global::ILGPU.Util.TrimmingAnnotations.StructureLayout)]
        private static void FlattenStructFieldsForUniformRecursive(object structValue, List<object> results, ref int fieldCounter)
        {
            var fields = structValue.GetType().GetFields(BindingFlags.Public | BindingFlags.Instance);
            foreach (var field in fields)
            {
                var fieldVal = field.GetValue(structValue);
                if (fieldVal != null && fieldVal.GetType().IsValueType && !fieldVal.GetType().IsPrimitive && !fieldVal.GetType().IsEnum)
                {
                    // Nested struct — recurse (flatten into same level)
                    FlattenStructFieldsForUniformRecursive(fieldVal, results, ref fieldCounter);
                }
                else
                {
                    // Leaf primitive field
                    string path = $"field_{fieldCounter}";
                    string scalarType = fieldVal switch
                    {
                        int => "int",
                        uint => "uint",
                        float => "float",
                        double => "float",
                        bool => "bool",
                        byte or sbyte or short or ushort or long => "int",
                        ulong => "uint",
                        _ => "float"
                    };
                    object value = fieldVal switch
                    {
                        int iVal => iVal,
                        uint uiVal => uiVal,
                        float fVal => fVal,
                        double dVal => (float)dVal,
                        bool bVal => bVal ? 1 : 0,
                        byte bv => (int)bv,
                        sbyte sbv => (int)sbv,
                        short sv => (int)sv,
                        ushort usv => (int)usv,
                        long lv => (int)lv,
                        ulong ulv => (uint)ulv,
                        _ => fieldVal ?? 0
                    };
                    results.Add(new GLUniformField { path = path, scalarType = scalarType, value = EncodeUniformScalarValue(value, scalarType) });
                    fieldCounter++;
                }
            }
        }

        /// <summary>
        /// Decomposes a body-struct kernel argument into per-field buffer_ref dispatch
        /// entries. For each ArrayView field of the user struct, emits a buffer_ref
        /// with synthetic paramIndex = (glslParamIndex + 1) * 1000 + fieldIdx so the
        /// GLSL kernel's per-field samplers (u_param{N}_f{M}) can be located by
        /// glWorker.js. Scalar (primitive) fields are emitted as standard scalar
        /// uniforms with the same synthetic param index encoding.
        /// </summary>
        [UnconditionalSuppressMessage("Trimming", "IL2075", Justification = global::ILGPU.Util.TrimmingAnnotations.StructureLayout)]
        private static readonly System.Collections.Concurrent.ConcurrentDictionary<Type, List<SpawnDev.ILGPU.CodeGen.ClrStructLeaf>> s_structLeaves = new();

        /// <summary>A user struct's leaves in IR order (see <see cref="SpawnDev.ILGPU.CodeGen.KernelParameterKinds.FlattenUserStruct"/>), cached per type.</summary>
        private static List<SpawnDev.ILGPU.CodeGen.ClrStructLeaf> FlattenedStructLeaves(Type structType) =>
            s_structLeaves.GetOrAdd(structType, SpawnDev.ILGPU.CodeGen.KernelParameterKinds.FlattenUserStruct);

        private static void EmitBodyStructDispatch(
            object structArg,
            int glslParamIndex,
            WebGLCompiledKernel compiledKernel,
            WebGLAccelerator webGlAccel,
            List<object> jsParams)
        {
            var manifestEntries = compiledKernel.BodyStructManifest
                .Where(e => e.ParamIndex == glslParamIndex)
                .OrderBy(e => e.FieldIndex)
                .ToList();
            // the struct's leaves in IR order (a nested struct contributes its own fields): the manifest's
            // ClrFieldIndex counts these, not the struct's direct fields
            var clrFields = FlattenedStructLeaves(structArg.GetType());

            foreach (var entry in manifestEntries)
            {
                if (entry.ClrFieldIndex < 0 || entry.ClrFieldIndex >= clrFields.Count)
                    throw new Exception(
                        $"Body struct on param {glslParamIndex} has manifest C# field index " +
                        $"{entry.ClrFieldIndex} (IR field index {entry.FieldIndex}) but the C# struct " +
                        $"has {clrFields.Count} leaf fields.");
                var clrField = clrFields[entry.ClrFieldIndex];
                var fieldValue = clrField.GetValue(structArg);

                if (entry.IsView)
                {
                    var view = fieldValue as IArrayView;
                    if (view == null)
                    {
                        var rc = GetOrCreateReflectionCache(clrField.Field.FieldType);
                        if (rc.BaseViewProperty != null && fieldValue != null)
                            view = rc.BaseViewProperty.GetValue(fieldValue) as IArrayView;
                    }
                    if (view == null)
                        throw new Exception(
                            $"Body struct field '{clrField.Name}' on param {glslParamIndex} " +
                            $"is declared as a view but the runtime value is not an IArrayView.");

                    var contiguous = view as IContiguousArrayView;
                    if (contiguous == null)
                    {
                        var rc2 = GetOrCreateReflectionCache(view.GetType());
                        contiguous = (rc2.BaseViewProperty != null
                            ? rc2.BaseViewProperty.GetValue(view)
                            : view) as IContiguousArrayView;
                    }
                    if (contiguous == null)
                        throw new Exception(
                            $"Body struct field '{clrField.Name}' on param {glslParamIndex} " +
                            $"is not a contiguous buffer.");

                    var memBuffer = contiguous.Buffer as WebGLMemoryBuffer;
                    if (memBuffer == null)
                        throw new Exception(
                            $"Body struct field '{clrField.Name}' has no WebGL memory buffer.");

                    int length = (int)contiguous.Length;
                    int elementOffset = (int)contiguous.Index;

                    webGlAccel.EnsureBufferInWorker(memBuffer, entry.GlslElementType);

                    jsParams.Add(new GLParamBufferRef
                    {
                        bufferId = memBuffer.WorkerBufferId,
                        paramIndex = entry.SyntheticParamIndex,
                        elementCount = length,
                        elementOffset = elementOffset
                    });
                }
                else if (entry.IsScalar)
                {
                    // Scalar field of body struct — emit as standard scalar uniform
                    // with the synthetic param index. glWorker.js will resolve the
                    // u_param{realN}_f{M} uniform name from the synthetic encoding.
                    string scalarType = fieldValue switch
                    {
                        int => "int",
                        uint => "uint",
                        float => "float",
                        double => "float",
                        bool => "bool",
                        byte or sbyte or short or ushort or long => "int",
                        ulong => "uint",
                        _ => "float"
                    };
                    object scalarValue = fieldValue switch
                    {
                        int iv => iv,
                        uint uv => uv,
                        float fv => fv,
                        double dv => (float)dv,
                        bool bv => bv ? 1 : 0,
                        byte bv => (int)bv,
                        sbyte sbv => (int)sbv,
                        short sv => (int)sv,
                        ushort usv => (int)usv,
                        long lv => (int)lv,
                        ulong ulv => (uint)ulv,
                        _ => fieldValue ?? 0
                    };
                    jsParams.Add(new GLParamScalar
                    {
                        paramIndex = entry.SyntheticParamIndex,
                        scalarType = scalarType,
                        value = EncodeUniformScalarValue(scalarValue, scalarType)
                    });
                }
            }
        }

        #endregion
    }

    /// <summary>
    /// Represents a compiled WebGL2 kernel ready for execution.
    /// </summary>
    public class WebGLKernel : Kernel
    {
        /// <summary>Creates the kernel.</summary>
        /// <param name="accelerator">The owning accelerator.</param>
        /// <param name="compiledKernel">The compiled WebGL kernel.</param>
        /// <param name="launcher">The kernel launcher method.</param>
        public WebGLKernel(Accelerator accelerator, CompiledKernel compiledKernel, MethodInfo launcher)
            : base(accelerator, compiledKernel, launcher) { }

        /// <summary>
        /// Gets the WebGL-specific compiled kernel.
        /// </summary>
        public new WebGLCompiledKernel CompiledKernel => (WebGLCompiledKernel)base.CompiledKernel;

        /// <inheritdoc/>
        public override void LaunchBoxed(AcceleratorStream stream, object dimension, object[] args) =>
            WebGLAccelerator.RunKernel(this, stream, dimension, args);

        /// <inheritdoc/>
        protected override void DisposeAcceleratorObject(bool disposing) { }
    }
}
