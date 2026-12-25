// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2017-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: Context.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Backends;
using ILGPU.Backends.IL;
using ILGPU.Frontend;
using ILGPU.Frontend.DebugInformation;
using ILGPU.IR;
using ILGPU.IR.Intrinsics;
using ILGPU.IR.Transformations;
using ILGPU.IR.Types;
using ILGPU.Resources;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using ILGPU.Util;
using System;
using System.Collections;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Diagnostics;
using System.Linq;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;

namespace ILGPU
{
    /// <summary>
    /// Represents an abstract context extensions that can store additional data.
    /// </summary>
    public abstract class ContextExtension : CachedExtension { }

    /// <summary>
    /// Represents the main ILGPU context.
    /// </summary>
    /// <remarks>Members of this class are thread-safe.</remarks>
    public sealed partial class Context : CachedExtensionBase<ContextExtension>
    {
        #region Constants

        /// <summary>
        /// The name of the dynamic runtime assembly.
        /// </summary>
        public const string RuntimeAssemblyName = RuntimeSystem.AssemblyName;

        /// <summary>
        /// Represents the general ILGPU assembly name.
        /// </summary>
        public const string AssemblyName = "ILGPU";

        /// <summary>
        /// Represents the general ILGPU assembly module name.
        /// </summary>
        public const string FullAssemblyModuleName = AssemblyName + ".dll";

        #endregion

        #region Nested Types

        /// <summary>
        /// Represents an enumerable collection of all devices of a specific type.
        /// </summary>
        /// <typeparam name="TDevice">The device class type.</typeparam>
        public readonly ref struct DeviceCollection<TDevice>
            where TDevice : Device
        {
            #region Nested Types

            /// <summary>
            /// Returns an enumerator to enumerate all registered devices of the parent
            /// type.
            /// </summary>
            public ref struct Enumerator
            {
                private List<Device>.Enumerator enumerator;

                /// <summary>
                /// Constructs a new use enumerator.
                /// </summary>
                /// <param name="devices">The list of all devices.</param>
                internal Enumerator(List<Device> devices)
                {
                    enumerator = devices.GetEnumerator();
                }

                /// <summary>
                /// Returns the current use.
                /// </summary>
                public TDevice Current => enumerator.Current.AsNotNullCast<TDevice>();

                /// <summary cref="IEnumerator.MoveNext"/>
                [MethodImpl(MethodImplOptions.AggressiveInlining)]
                public bool MoveNext() => enumerator.MoveNext();
            }

            #endregion

            private readonly List<Device> devices;

            /// <summary>
            /// Constructs a new device collection.
            /// </summary>
            /// <param name="deviceList">The list of all devices.</param>
            internal DeviceCollection(List<Device> deviceList)
            {
                devices = deviceList;
            }

            /// <summary>
            /// Returns the device type of this collection.
            /// </summary>
            public readonly AcceleratorType AcceleratorType =>
                DeviceTypeAttribute.GetAcceleratorType(typeof(TDevice));

            /// <summary>
            /// Returns the number of registered devices.
            /// </summary>
            public readonly int Count => devices.Count;

            /// <summary>
            /// Returns the i-th device.
            /// </summary>
            /// <param name="deviceIndex">
            /// The relative device index of the specific device type. 0 here refers to
            /// the first device of this type, 1 to the second, etc.
            /// </param>
            /// <returns>The i-th device.</returns>
            public readonly TDevice this[int deviceIndex]
            {
                get
                {
                    if (deviceIndex < 0)
                        throw new ArgumentOutOfRangeException(nameof(deviceIndex));
                    return deviceIndex < Count
                        ? devices[deviceIndex].AsNotNullCast<TDevice>()
                        : throw new NotSupportedException(
                            RuntimeErrorMessages.NotSupportedTargetAccelerator);
                }
            }

            /// <summary>
            /// Returns an enumerator to enumerate all uses devices.
            /// </summary>
            /// <returns>The enumerator.</returns>
            public readonly Enumerator GetEnumerator() => new Enumerator(devices);
        }

        #endregion

        #region Static

        /// <summary>
        /// Returns the current ILGPU version.
        /// </summary>
        public static string Version { get; }

        /// <summary>
        /// Represents an aggressive inlining attribute builder.
        /// </summary>
        /// <remarks>Note that this attribute will not enforce inlining.</remarks>
        internal static CustomAttributeBuilder InliningAttributeBuilder { get; }

        /// <summary>
        /// Initializes all static context attributes.
        /// </summary>
        static Context()
        {
            var versionString = Assembly.GetExecutingAssembly().
                GetCustomAttribute<AssemblyFileVersionAttribute>().ThrowIfNull()
                .Version;
            int offset = 0;
            for (int i = 0; i < 3; ++i)
                offset = versionString.IndexOf('.', offset + 1);
            Version = versionString.Substring(0, offset);

            InliningAttributeBuilder = new CustomAttributeBuilder(
                typeof(MethodImplAttribute).GetConstructor(
                    new Type[] { typeof(MethodImplOptions) })
                    .ThrowIfNull(),
                new object[] { MethodImplOptions.AggressiveInlining });
        }

        #endregion

        #region Events

        /// <summary>
        /// Will be called when a new accelerator has been created.
        /// </summary>
        public event EventHandler<Accelerator>? AcceleratorCreated;

        #endregion

        #region Instance

        /// <summary>
        /// The global counter for all method handles.
        /// </summary>
        private long methodHandleCounter;

        /// <summary>
        /// The synchronization semaphore for frontend workers.
        /// </summary>
        private readonly SemaphoreSlim codeGenerationSemaphore = new SemaphoreSlim(1);

        /// <summary>
        /// Excludes <see cref="ClearCache(ClearCacheMode)"/> from every kernel compile of this context. A compile holds it
        /// shared (<see cref="EnterCompilation"/>) from its IR construction to its finished backend code; ClearCache holds it
        /// exclusive. Without it a ClearCache on one thread ran in the middle of a compile on another (Geordi, reading
        /// 5.4.44's ReleaseCompilerCaches, 2026-11-22): codeGenerationSemaphore covers only the frontend phase, and the
        /// backend compile (Backend.Compile(Method, ...)) runs after it, so IRContext.methods, the type unification of
        /// TypeContext and the CPU backend's argument-mapper dictionary could be emptied under a live compile. Recursive,
        /// because a compile nests (Backend.Compile(entry) = PreCompileKernelMethod + Compile(Method), each also taking it).
        /// </summary>
        private readonly ReaderWriterLockSlim compilationLock =
            new ReaderWriterLockSlim(LockRecursionPolicy.SupportsRecursion);

        /// <summary>
        /// Enters a kernel compile of this context: <see cref="ClearCache(ClearCacheMode)"/> waits until every compile
        /// scope is left, and a compile scope entered while a ClearCache runs waits for it. Compiles do not exclude each
        /// other. Do not take a lock inside the scope that another compile could hold while waiting for this scope (the
        /// accelerator's kernel-cache lock is taken BEFORE it, never inside it).
        /// </summary>
        internal ReadOnlyScopedLock EnterCompilation() => compilationLock.EnterReadScope();

        /// <summary>
        /// The compiled intrinsic implementations of all backends of this context. The references are weak: a backend that
        /// nobody disposed must not live as long as its context.
        /// </summary>
        private readonly List<WeakReference<IIntrinsicImplementationStore>> intrinsicStores =
            new List<WeakReference<IIntrinsicImplementationStore>>();

        /// <summary>
        /// Adds a store that <see cref="ClearCache(ClearCacheMode)"/> has to release.
        /// </summary>
        internal void RegisterIntrinsicStore(IIntrinsicImplementationStore store)
        {
            lock (intrinsicStores)
            {
                intrinsicStores.RemoveAll(entry => !entry.TryGetTarget(out _));
                intrinsicStores.Add(new WeakReference<IIntrinsicImplementationStore>(store));
            }
        }

        /// <summary>
        /// Removes a store that is being disposed.
        /// </summary>
        internal void UnregisterIntrinsicStore(IIntrinsicImplementationStore store)
        {
            lock (intrinsicStores)
            {
                intrinsicStores.RemoveAll(entry =>
                    !entry.TryGetTarget(out var target) || ReferenceEquals(target, store));
            }
        }

        /// <summary>
        /// Releases the intrinsic implementations of all backends (5.4.99). They refer to the types of this context: a
        /// group scan compiled after its types were cleared called helpers compiled before, with types that no longer
        /// match, and the kernel failed to compile.
        /// </summary>
        private void ReleaseIntrinsicImplementations()
        {
            lock (intrinsicStores)
            {
                foreach (var entry in intrinsicStores)
                {
                    if (entry.TryGetTarget(out var store))
                        store.ReleaseImplementations();
                }
            }
        }

        /// <summary>
        /// An internal mapping of accelerator types to individual devices.
        /// </summary>
        private readonly Dictionary<AcceleratorType, List<Device>> deviceMapping;

        /// <summary>
        /// Log what <c>Dispose</c> does with the registered devices. Off by default.
        /// </summary>
        /// <remarks>
        /// A browser Device owns a live JS handle (a GPUAdapter, a WebGL context) and must be released;
        /// a desktop Device owns nothing and is not IDisposable. This says which happened, because
        /// "the fix is in the build" and "the fix ran" are different claims.
        /// </remarks>
        /// <remarks>
        /// ⚠️ Turn this on before theorising about Context lifetime. It is what proved the device-release
        /// fix below had never executed: the trace printed NOTHING, which ruled out "the loop ran and the
        /// release no-opped" and pointed at the assembly actually loaded in the browser.
        /// </remarks>
        public static bool ContextDisposeTrace { get; set; }

        /// <summary>
        /// Constructs a new ILGPU main context
        /// </summary>
        /// <param name="builder">The parent builder instance.</param>
        /// <param name="devices">The array of accelerator descriptions.</param>
        internal Context(
            Builder builder,
            ImmutableArray<Device> devices)
        {
            InstanceId = InstanceId.CreateNew();
            TargetPlatform = Backend.RuntimePlatform;
            RuntimeSystem = new RuntimeSystem();
            Properties = builder.InstantiateProperties();

            // Initialize verifier
            Verifier = builder.EnableVerifier ? Verifier.Instance : Verifier.Empty;

            // Initialize main contexts
            TypeContext = new IRTypeContext(this);
            IRContext = new IRContext(this);

            // Initialize intrinsic manager
            IntrinsicManager = builder.IntrinsicManager;

            // Create frontend
            DebugInformationManager? frontendDebugInformationManager =
                Properties.DebugSymbolsMode > DebugSymbolsMode.Disabled
                ? DebugInformationManager
                : null;

            ILFrontend = builder.EnableParallelCodeGenerationInFrontend
                ? new ILFrontend(this, frontendDebugInformationManager)
                : new ILFrontend(this, frontendDebugInformationManager, 1);

            // Create default IL backend
            DefautltILBackend = new DefaultILBackend(this);

            // Initialize default transformer
            ContextTransformer = Optimizer.CreateTransformer(
                Properties.OptimizationLevel,
                TransformerConfiguration.Transformed,
                Properties.InliningMode);

            // Initialize the default CPU device
            // NB: Ensure that the current accelerator is not changed when creating the
            // implicit CPU accelerator. Otherwise, we may unintentionally initialize
            // Accelerator.Current before an accelerator has been created by the user.
            var currentAccelerator = Accelerator.Current;
            CPUAccelerator = new CPUAccelerator(
                this,
                CPUDevice.Implicit,
                CPUAcceleratorMode.Parallel,
                ThreadPriority.Lowest);
            Debug.Assert(Accelerator.Current == currentAccelerator);

            // Initialize all devices
            Devices = devices;
            if (devices.IsDefaultOrEmpty)
            {
                // Add a default CPU device
                Devices = ImmutableArray.Create<Device>(CPUDevice.Default);
            }

            // Create a mapping
            deviceMapping = new Dictionary<AcceleratorType, List<Device>>(Devices.Length);
            foreach (var device in Devices)
            {
                if (!deviceMapping.TryGetValue(device.AcceleratorType, out var devs))
                {
                    devs = new List<Device>(8);
                    deviceMapping.Add(device.AcceleratorType, devs);
                }
                devs.Add(device);
            }
        }

        #endregion

        #region Properties

        /// <summary>
        /// The "default" CPU accelerator used for all implicitly allocated CPU buffers.
        /// </summary>
        internal CPUAccelerator CPUAccelerator { get; }

        /// <summary>
        /// Returns the current instance id.
        /// </summary>
        internal InstanceId InstanceId { get; }

        /// <summary>
        /// All registered devices.
        /// </summary>
        public ImmutableArray<Device> Devices { get; }

        /// <summary>
        /// Returns the current target platform.
        /// </summary>
        public TargetPlatform TargetPlatform { get; }

        /// <summary>
        /// Returns the associated runtime system class.
        /// </summary>
        public RuntimeSystem RuntimeSystem { get; }

        /// <summary>
        /// Returns true if this context uses assertion checks.
        /// </summary>
        public ContextProperties Properties { get; }

        #endregion

        #region Internal Properties

        /// <summary>
        /// Returns the main IR context.
        /// </summary>
        internal IRContext IRContext { get; }

        /// <summary>
        /// Returns the associated IL frontend.
        /// </summary>
        internal ILFrontend ILFrontend { get; }

        /// <summary>
        /// Returns the associated default IL backend.
        /// </summary>
        internal ILBackend DefautltILBackend { get; }

        /// <summary>
        /// Returns the internal verifier instance.
        /// </summary>
        internal Verifier Verifier { get; }

        /// <summary>
        /// Returns the main debug-information manager.
        /// </summary>
        internal DebugInformationManager DebugInformationManager { get; } =
            new DebugInformationManager();

        /// <summary>
        /// Returns the main type context.
        /// </summary>
        public IRTypeContext TypeContext { get; }

        /// <summary>
        /// Returns the default context transformer.
        /// </summary>
        internal Transformer ContextTransformer { get; }

        /// <summary>
        /// Returns the underlying intrinsic manager.
        /// </summary>
        internal IntrinsicImplementationManager IntrinsicManager { get; }

        #endregion

        #region Methods

        /// <summary>
        /// Gets a specific device of the given type using a relative device index.
        /// </summary>
        /// <typeparam name="TDevice">The device class type.</typeparam>
        /// <param name="deviceIndex">
        /// The relative device index of the specific device type. 0 here refers to the
        /// first device of this type, 1 to the second, etc.
        /// </param>
        /// <returns>The device instance.</returns>
        public TDevice GetDevice<TDevice>(int deviceIndex)
            where TDevice : Device =>
            GetDevices<TDevice>()[deviceIndex];

        /// <summary>
        /// Gets all devices of the given type.
        /// </summary>
        /// <typeparam name="TDevice">The device class type.</typeparam>
        /// <returns>All device instances.</returns>
        public DeviceCollection<TDevice> GetDevices<TDevice>()
            where TDevice : Device
        {
            var type = DeviceTypeAttribute.GetAcceleratorType(typeof(TDevice));
            return deviceMapping.TryGetValue(type, out var devices)
                ? new DeviceCollection<TDevice>(devices)
                : new DeviceCollection<TDevice>(new List<Device>());
        }

        /// <summary>
        /// Attempts to return the most optimal single device.
        /// </summary>
        /// <param name="preferCPU">Always returns CPU device 0.</param>
        /// <returns>Selected device.</returns>
        public Device GetPreferredDevice(bool preferCPU) =>
            GetPreferredDevices(preferCPU, matchingDevicesOnly: false).First();

        /// <summary>
        /// Attempts to return the most optimal set of devices.
        /// </summary>
        /// <param name="preferCPU">Always returns first CPU device.</param>
        /// <param name="matchingDevicesOnly">Only returns matching devices.</param>
        /// <returns>Selected devices.</returns>
        public IEnumerable<Device> GetPreferredDevices(
            bool preferCPU,
            bool matchingDevicesOnly)
        {
            // The CPU devices: the Velocity (SIMD) devices first, then the plain CPU ones
            IEnumerable<Device> GetCPUDevices()
            {
                var cpuDevices = new List<Device>();
                if (deviceMapping.TryGetValue(AcceleratorType.Velocity, out var velocity))
                    cpuDevices.AddRange(velocity);
                if (deviceMapping.TryGetValue(AcceleratorType.CPU, out var cpu))
                    cpuDevices.AddRange(cpu);
                return cpuDevices.Count > 0
                    ? cpuDevices
                    : throw new NotSupportedException(
                            RuntimeErrorMessages.NotSupportedTargetAccelerator);
            }

            if (preferCPU)
                return GetCPUDevices();

            // Velocity reports an unlimited memory size: it must not win by memory
            var sorted = Devices
                .OrderByDescending(d => d.MemorySize)
                .Where(d =>
                    d.AcceleratorType != AcceleratorType.CPU &&
                    d.AcceleratorType != AcceleratorType.Velocity)
                .ToList();

            if (sorted.Count > 0)
            {
                if (matchingDevicesOnly)
                {
                    Device toMatch = sorted.First();
                    return sorted.Where(
                        d =>
                        d.AcceleratorType == toMatch.AcceleratorType &&
                        d.MemorySize == toMatch.MemorySize);
                }
                else
                {
                    return sorted;
                }
            }
            else
            {
                return GetCPUDevices();
            }
        }

        /// <summary>
        /// Creates a new unique method handle.
        /// </summary>
        /// <returns>A new unique method handle.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal long CreateMethodHandle() =>
            Interlocked.Add(ref methodHandleCounter, 1);

        /// <summary>
        /// Releases the internal code-generation lock.
        /// </summary>
        internal void ReleaseCodeGenerationLock() =>
            codeGenerationSemaphore.Release();

        /// <summary>
        /// Begins a new code generation phase.
        /// </summary>
        /// <returns>The new code generation phase.</returns>
        public ContextCodeGenerationPhase BeginCodeGeneration() =>
            BeginCodeGeneration(IRContext);

        /// <summary>
        /// Begins a new code generation phase.
        /// </summary>
        /// <returns>The new code generation phase.</returns>
        public ContextCodeGenerationPhase BeginCodeGeneration(IRContext irContext)
        {
            if (irContext == null)
                throw new ArgumentNullException(nameof(irContext));
            codeGenerationSemaphore.Wait();
            return new ContextCodeGenerationPhase(this, irContext);
        }

        /// <summary>
        /// Begins a new code generation phase (asynchronous).
        /// </summary>
        /// <returns>The new code generation phase.</returns>
        public Task<ContextCodeGenerationPhase> BeginCodeGenerationAsync() =>
            Task.Run(new Func<ContextCodeGenerationPhase>(BeginCodeGeneration));

        /// <summary>
        /// Begins a new code generation phase (asynchronous).
        /// </summary>
        /// <returns>The new code generation phase.</returns>
        public Task<ContextCodeGenerationPhase> BeginCodeGenerationAsync(
            IRContext irContext) =>
            irContext == null
            ? throw new ArgumentNullException(nameof(irContext))
            : Task.Run(() => BeginCodeGeneration(irContext));

        /// <summary>
        /// Clears internal caches. However, this does not affect individual accelerator
        /// caches.
        /// </summary>
        /// <param name="mode">The clear mode.</param>
        /// <remarks>
        /// Thread-safe (5.4.44): it waits for kernel compiles running on other threads to finish, and kernels loaded
        /// while it runs wait for it. It must not be called from inside a kernel compile on the same thread
        /// (a backend hook): that throws <see cref="InvalidOperationException"/>.
        /// </remarks>
        public override void ClearCache(ClearCacheMode mode)
        {
            if (compilationLock.IsReadLockHeld)
            {
                throw new InvalidOperationException(
                    "Context.ClearCache was called from inside a kernel compile on the same thread; " +
                    "call it after the kernel load returns.");
            }
            using var exclusive = compilationLock.EnterWriteScope();
            IRContext.ClearCache(mode);
            ReleaseIntrinsicImplementations();
            TypeContext.ClearCache(mode);
            DebugInformationManager.ClearCache(mode);
            DefautltILBackend.ClearCache(mode);
            RuntimeSystem.ClearCache(mode);

            base.ClearCache(mode);
        }

        /// <summary>
        /// Raises the corresponding <see cref="AcceleratorCreated"/> event.
        /// </summary>
        /// <param name="accelerator">The new accelerator.</param>
        internal void OnAcceleratorCreated(Accelerator accelerator) =>
            AcceleratorCreated?.Invoke(this, accelerator);

        #endregion

        #region Enumerable

        /// <summary>
        /// Returns an accelerator description enumerator.
        /// </summary>
        public ImmutableArray<Device>.Enumerator GetEnumerator() =>
            Devices.GetEnumerator();

        #endregion

        #region IDisposable

        /// <summary cref="DisposeBase.Dispose(bool)"/>
        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                // ⚠️ Traces each step so a THROW is attributable. The caller in a test harness is
                // `try { context.Dispose(); } catch { }`, so a failure in any step here is silent and
                // every later step - including the device release below - is simply skipped. The last
                // line printed names the step that threw.
                void Step(string name)
                {
                    if (ContextDisposeTrace) Console.WriteLine("[ILGPU] Context.Dispose: " + name);
                }

                Step("enter");
                // ⚠️ RELEASE EVERY CACHE FIRST, via ILGPU's own ClearCache API rather than by hand: it
                // reaches DebugInformationManager, DefautltILBackend and RuntimeSystem as well as the IR
                // and type contexts. A disposed Context has no business still holding its IR graph and
                // type universe, and in a browser - where the Context is rooted - that graph is what
                // exhausts the Wasm managed heap. MEASURED: steady-state growth per test fell from
                // 0.73 MiB to 0.20 MiB once the graph was released.
                Step("clearCache"); try { ClearCache(ClearCacheMode.Everything); } catch { }
                Step("CPUAccelerator"); CPUAccelerator.Dispose();

                Step("codeGenerationSemaphore"); codeGenerationSemaphore.Dispose();
                Step("compilationLock"); compilationLock.Dispose();
                Step("IRContext"); IRContext.Dispose();

                Step("ILFrontend"); ILFrontend.Dispose();
                Step("DefautltILBackend"); DefautltILBackend.Dispose();

                Step("DebugInformationManager"); DebugInformationManager.Dispose();
                Step("TypeContext"); TypeContext.Dispose();
                Step("devices");

                // ⚠️ RELEASE THE REGISTERED DEVICES. ILGPU's Device is not IDisposable upstream because a
                // desktop device is a description - a CUDA ordinal, a CL device id - that owns nothing. A
                // BROWSER device is not: it holds a live JS handle (a GPUAdapter, a WebGL context) obtained
                // during enumeration, and nothing else ever releases it.
                //
                // MEASURED 2026-09-02 by dumping SpawnJS's object table from the demo console mid-run:
                // ~36 live GPUAdapter objects, ONE PER CONTEXT created, each pinning real GPU driver
                // resources for the life of the page. Every Context.Create().AllAccelerators() leaked one.
                //
                // Devices that own nothing simply do not implement IDisposable and are unaffected.
                //
                // ⚠️ OWNERSHIP: a Context owns the devices its builder registered. ToContext() snapshots the
                // builder's registry, so calling it TWICE on one builder hands both Contexts the SAME Device
                // instances and the first disposal releases the shared handle. Build one Context per builder.
                // Verified 2026-09-02 that every ToContext() call in these repos has its own Context.Create()
                // (49/49 in WasmTests, 7/7 in Example 04). A device adopted from OUTSIDE - see
                // WebGPUAccelerator.CreateAsync(externalDevice) - is not registered here and stays the
                // caller's to release, which is correct: we did not open that handle.
                // ⚠️ Reports what it actually did. Claiming this fixes a leak without watching it run is
                // how the first attempt shipped believing it worked while the adapter count kept climbing.
                int deviceCount = 0, disposedCount = 0, failedCount = 0;
                foreach (var device in Devices)
                {
                    deviceCount++;
                    if (device is IDisposable disposableDevice)
                    {
                        try { disposableDevice.Dispose(); disposedCount++; }
                        catch { failedCount++; }
                    }
                }
                if (ContextDisposeTrace)
                    Console.WriteLine($"[ILGPU] Context.Dispose: {deviceCount} device(s), "
                                    + $"{disposedCount} disposed, {failedCount} threw");
            }
            base.Dispose(disposing);
        }

        #endregion
    }

    /// <summary>
    /// A single code generation phase.
    /// </summary>
    public sealed class ContextCodeGenerationPhase : DisposeBase
    {
        #region Instance

        /// <summary>
        /// Constructs a new code generation phase.
        /// </summary>
        /// <param name="context">The current context.</param>
        /// <param name="irContext">The current IR context.</param>
        internal ContextCodeGenerationPhase(
            Context context,
            IRContext irContext)
        {
            Debug.Assert(context != null, "Invalid context");
            Debug.Assert(irContext != null, "Invalid IR context");
            Context = context;
            IRContext = irContext;
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the main context.
        /// </summary>
        public Context Context { get; }

        /// <summary>
        /// Returns the current IR context.
        /// </summary>
        public IRContext IRContext { get; }

        /// <summary>
        /// Returns true if the code generation has failed.
        /// </summary>
        public bool IsFaulted => Context.ILFrontend.IsFaulted;

        /// <summary>
        /// Returns the exception from code generation failure.
        /// </summary>
        public Exception? LastException => Context.ILFrontend.LastException;

        #endregion

        #region Methods

        /// <summary>
        /// Starts a new frontend code-generation phase.
        /// </summary>
        /// <returns>The frontend code-generation phase.</returns>
        public CodeGenerationPhase BeginFrontendCodeGeneration() =>
            Context.ILFrontend.BeginCodeGeneration(IRContext);

        /// <summary>
        /// Optimizes the IR.
        /// </summary>
        public void Optimize() => IRContext.Optimize();

        #endregion

        #region IDisposable

        /// <summary cref="DisposeBase.Dispose(bool)"/>
        protected override void Dispose(bool disposing)
        {
            if (disposing)
                Context.ReleaseCodeGenerationLock();
            base.Dispose(disposing);
        }

        #endregion
    }
}
