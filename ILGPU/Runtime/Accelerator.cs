// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2016-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: Accelerator.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Backends;
using ILGPU.Frontend.Intrinsic;
using ILGPU.Resources;
using ILGPU.Util;
using System;
using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;
using System.IO;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;

namespace ILGPU.Runtime
{
    /// <summary>
    /// Represents the general type of an accelerator.
    /// </summary>
    public enum AcceleratorType : int
    {
        /// <summary>
        /// Represents a CPU accelerator.
        /// </summary>
        CPU,

        /// <summary>
        /// Represents a SIMD CPU performance accelerator.
        /// </summary>
        Velocity,

        /// <summary>
        /// Represents a Cuda accelerator.
        /// </summary>
        Cuda,

        /// <summary>
        /// Represents an OpenCL accelerator (CPU/GPU via OpenCL).
        /// </summary>
        OpenCL,

        /// <summary>
        /// Represents a WebGPU accelerator (GPU via WebGPU in browsers/WASM).
        /// </summary>
        WebGPU,

        /// <summary>
        /// Represents a WebGL2 accelerator (GPU via WebGL2 Transform Feedback in browsers/WASM).
        /// </summary>
        WebGL,

        /// <summary>
        /// Represents a WebAssembly compute accelerator (CPU threads via Web Workers).
        /// </summary>
        Wasm,

        /// <summary>
        /// Represents a P2P accelerator that distributes kernels across connected
        /// devices via SpawnDev.WebTorrent WebRTC data channels.
        /// </summary>
        P2P,
    }


    /// <summary>
    /// An abstract builder type for accelerators.
    /// </summary>
    public interface IAcceleratorBuilder
    {
        /// <summary>
        /// Returns the type of the associated accelerator.
        /// </summary>
        AcceleratorType AcceleratorType { get; }

        /// <summary>
        /// Creates a new accelerator instance.
        /// </summary>
        /// <param name="context">The context instance.</param>
        /// <returns>The created accelerator instance.</returns>
        Accelerator CreateAccelerator(Context context);
    }

    /// <summary>
    /// Represents an abstract accelerator extension that can store additional data.
    /// </summary>
    public abstract class AcceleratorExtension : CachedExtension { }

    /// <summary>
    /// Represents a general abstract accelerator.
    /// </summary>
    /// <remarks>Members of this class are not thread safe.</remarks>
    public abstract partial class Accelerator :
        CachedExtensionBase<AcceleratorExtension>,
        IDevice
    {
        #region Static

        /// <summary>
        /// Returns the current accelerator type.
        /// </summary>
        /// <remarks>
        /// Note that this static property is also accessible within kernels.
        /// </remarks>
        public static AcceleratorType CurrentType
        {
            [AcceleratorIntrinsic(AcceleratorIntrinsicKind.CurrentType)]
            get => managedCurrentType;
        }

        /// <summary>
        /// The value of <see cref="CurrentType"/> in managed code (and in kernels on the
        /// CPU accelerator, which runs their IL). Kernels on every other backend never
        /// read it: the frontend turns the property into an IR value that each backend
        /// folds to its own type. The exception is Velocity, which runs some launches
        /// through its internal CPU accelerator (small ones, and wide ones that are
        /// faster there): such a kernel has to see Velocity, so the thread that runs it
        /// says so (<see cref="SetManagedCurrentType"/>).
        /// </summary>
        /// <remarks>
        /// 🔴 A FIELD, not a literal in the getter. With <c>get => AcceleratorType.CPU</c>
        /// the trimmer (ILLink) treated the getter as a constant and replaced every call
        /// to it in a trimmed assembly with the literal 0 (CPU): in a trimmed app (every
        /// browser app) <c>CudaAsm.IsSupported</c> became <c>0 == 2</c> in ILGPU.dll, so a
        /// kernel saw no Accelerator.CurrentType at all, CUDA never ran the guarded PTX and
        /// Wasm kept the dead PTX branch (2026-11-30, the linked ILGPU.dll of the Demo:
        /// get_IsSupported = ldc.i4.0 ldc.i4.2 ceq ret).
        /// Of each thread, and without an initializer, which would run on one thread only:
        /// the default is <see cref="AcceleratorType.CPU"/>.
        /// </remarks>
        [ThreadStatic]
        private static AcceleratorType managedCurrentType;

        /// <summary>
        /// Sets what <see cref="CurrentType"/> says to managed code on this thread.
        /// </summary>
        /// <returns>What it said before.</returns>
        internal static AcceleratorType SetManagedCurrentType(AcceleratorType type)
        {
            var before = managedCurrentType;
            managedCurrentType = type;
            return before;
        }

        #endregion

        #region Events

        /// <summary>
        /// Will be raised if the accelerator is disposed.
        /// </summary>
        public event EventHandler? Disposed;

        #endregion

        #region Instance

        /// <summary>
        /// Main object for accelerator synchronization.
        /// </summary>
        [DebuggerBrowsable(DebuggerBrowsableState.Never)]
        private readonly object syncRoot = new object();

        /// <summary>
        /// The current volatile native pointer of this instance.
        /// </summary>
        [DebuggerBrowsable(DebuggerBrowsableState.Never)]
        private volatile IntPtr nativePtr;

        /// <summary>
        /// Constructs a new accelerator.
        /// </summary>
        /// <param name="context">The target context.</param>
        /// <param name="device">The device.</param>
        protected Accelerator(Context context, Device device)
        {
            Context = context
                ?? throw new ArgumentNullException(nameof(context));
            Device = device
                ?? throw new ArgumentNullException(nameof(device));
            WarpSize = device.WarpSize;
            MaxBufferLengthInBytes = device.MaxBufferLengthInBytes;
            InstanceId = InstanceId.CreateNew();

            InitKernelCache();
            InitLaunchCache();
            InitGC();

            // NB: Initialized later by derived classes.
            Backend = Utilities.InitNotNullable<Backend>();
            defaultStream = Utilities.InitNotNullable<AcceleratorStream>();
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the internal unique accelerator instance id.
        /// </summary>
        internal InstanceId InstanceId { get; }

        /// <summary>
        /// Returns the associated ILGPU context.
        /// </summary>
        public Context Context { get; }

        /// <summary>
        /// Returns the parent device.
        /// </summary>
        public Device Device { get; }

        /// <summary>
        /// Returns the default stream of this accelerator, or the one that
        /// <see cref="WithDefaultStream(AcceleratorStream)"/> put in its place for the
        /// calling flow.
        /// </summary>
        public AcceleratorStream DefaultStream
        {
            get => Volatile.Read(ref replacedDefaultStreams) == 0
                ? defaultStream
                : DefaultStreamReplacement.Find(this) ?? defaultStream;
            protected set => defaultStream = value;
        }

        private AcceleratorStream defaultStream;

        /// <summary>
        /// The number of open scopes of <see cref="WithDefaultStream(AcceleratorStream)"/>,
        /// in all flows. Without one, <see cref="DefaultStream"/> costs one more read.
        /// </summary>
        private int replacedDefaultStreams;

        /// <summary>
        /// Temporarily replaces <see cref="DefaultStream"/> with the given stream for the
        /// lifetime of the returned scope, in the calling flow only: this thread, what it
        /// awaits, and what is started from here. The previous default stream is back when
        /// the scope is disposed.
        /// </summary>
        /// <param name="stream">The stream to install as the default.</param>
        /// <returns>A scope that restores the previous default stream on dispose.</returns>
        /// <remarks>
        /// The implicitly-grouped <c>*StreamKernel</c> launchers read
        /// <see cref="DefaultStream"/> at launch time (not at load time), so swapping it
        /// reroutes every such launch onto <paramref name="stream"/> with no call-site
        /// changes. This is the supported way to point an entire existing kernel pipeline
        /// at one capturable CUDA stream for graph capture without rewriting each operator
        /// to use the explicit-stream launchers.
        /// <para>
        /// Other threads and other async flows keep their default stream (5.4.103; it was
        /// replaced for the whole accelerator before, and what they launched meanwhile went
        /// into this stream, or into the graph it records). Open the scope in the method
        /// that uses it: an async method that opens it and returns takes its change with it.
        /// </para>
        /// </remarks>
        public DefaultStreamScope WithDefaultStream(AcceleratorStream stream)
        {
            if (stream == null)
                throw new ArgumentNullException(nameof(stream));
            if (stream.Accelerator != this)
            {
                throw new ArgumentException(
                    "The stream belongs to a different accelerator.",
                    nameof(stream));
            }
            return new DefaultStreamScope(this, stream);
        }

        /// <summary>
        /// A scope that restores the previous <see cref="DefaultStream"/> when disposed.
        /// Created by <see cref="WithDefaultStream(AcceleratorStream)"/>.
        /// </summary>
        public readonly struct DefaultStreamScope : IDisposable
        {
            private readonly DefaultStreamReplacement? replacement;

            internal DefaultStreamScope(
                Accelerator accelerator,
                AcceleratorStream stream)
            {
                replacement = DefaultStreamReplacement.Begin(accelerator, stream);
            }

            /// <summary>
            /// Restores the previous default stream.
            /// </summary>
            public void Dispose() => replacement?.End();
        }

        /// <summary>
        /// A default stream that is replaced in one flow. Those of a flow form a chain, the
        /// last one first.
        /// </summary>
        internal sealed class DefaultStreamReplacement
        {
            private static readonly AsyncLocal<DefaultStreamReplacement?> Current = new();

            private readonly Accelerator accelerator;
            private readonly AcceleratorStream stream;
            private readonly DefaultStreamReplacement? previous;

            /// <summary>
            /// Not zero: the scope is over. A flow that was started within it and goes on
            /// still has this object in its chain.
            /// </summary>
            private int ended;

            private DefaultStreamReplacement(
                Accelerator accelerator,
                AcceleratorStream stream,
                DefaultStreamReplacement? previous)
            {
                this.accelerator = accelerator;
                this.stream = stream;
                this.previous = previous;
            }

            internal static DefaultStreamReplacement Begin(
                Accelerator accelerator,
                AcceleratorStream stream)
            {
                var replacement = new DefaultStreamReplacement(accelerator, stream, Open(Current.Value));
                Current.Value = replacement;
                Interlocked.Increment(ref accelerator.replacedDefaultStreams);
                return replacement;
            }

            internal static AcceleratorStream? Find(Accelerator accelerator)
            {
                for (var it = Current.Value; it is not null; it = it.previous)
                {
                    if (it.accelerator == accelerator && Volatile.Read(ref it.ended) == 0)
                        return it.stream;
                }
                return null;
            }

            internal void End()
            {
                if (Interlocked.Exchange(ref ended, 1) != 0)
                    return;
                Interlocked.Decrement(ref accelerator.replacedDefaultStreams);
                Current.Value = Open(Current.Value);
            }

            /// <summary>
            /// The first one of a chain whose scope is not over.
            /// </summary>
            private static DefaultStreamReplacement? Open(DefaultStreamReplacement? chain)
            {
                while (chain is not null && Volatile.Read(ref chain.ended) != 0)
                    chain = chain.previous;
                return chain;
            }
        }

        /// <summary>
        /// Returns the current native accelerator pointer.
        /// </summary>
        public IntPtr NativePtr
        {
            get => nativePtr;
            protected set => nativePtr = value;
        }

        /// <summary>
        /// Returns a kernel extent (a grouped index) with the maximum number of groups
        /// using the maximum number of threads per group to launch common grid-stride
        /// loop kernels.
        /// </summary>
        public (Index1D, Index1D) MaxNumGroupsExtent =>
            (NumMultiprocessors *
                (MaxNumThreadsPerMultiprocessor / MaxNumThreadsPerGroup),
            MaxNumThreadsPerGroup);

        /// <summary>
        /// Returns the primary backend of this accelerator.
        /// </summary>
        internal Backend Backend { get; private set; }

        /// <summary>
        /// The number of kernels this accelerator's backend has compiled (a kernel-cache hit does not count). Diagnostic.
        /// </summary>
        public long CompiledKernelCount => Backend?.CompiledKernelCount ?? 0;

        /// <summary>
        /// The number of kernels this accelerator loaded that its own kernel cache did not already hold: compiled, or
        /// rebuilt from a process-wide shader-artifact cache another accelerator filled (where
        /// <see cref="CompiledKernelCount"/> stays put). Diagnostic, for checks such as "a warm-up loads every kernel and
        /// the work after it loads none" that must not depend on what else ran in the process.
        /// </summary>
        public long LoadedKernelCount => Backend?.LoadedKernelCount ?? 0;

        #endregion

        #region Methods

        /// <summary>
        /// Initializes the current accelerator instance.
        /// </summary>
        /// <param name="backend">The backend to use.</param>
        protected void Init(Backend backend)
        {
            Backend = backend;
            OnAcceleratorCreated();
        }

        /// <summary>
        /// Invoked when the accelerator instance has been created.
        /// </summary>
        protected void OnAcceleratorCreated() => Context.OnAcceleratorCreated(this);

        /// <summary>
        /// Creates a new accelerator extension using the given provider.
        /// </summary>
        /// <typeparam name="TExtension">The type of the extension to create.</typeparam>
        /// <typeparam name="TExtensionProvider">
        /// The extension provided type to create the extension.
        /// </typeparam>
        /// <param name="provider">
        /// The extension provided to create the extension.
        /// </param>
        /// <returns>The created extension.</returns>
        public abstract TExtension CreateExtension<TExtension, TExtensionProvider>(
            TExtensionProvider provider)
            where TExtensionProvider : IAcceleratorExtensionProvider<TExtension>;

        /// <summary>
        /// Creates a new accelerator stream.
        /// </summary>
        /// <returns>The created accelerator stream.</returns>
        public AcceleratorStream CreateStream()
        {
            Bind(); return CreateStreamInternal();
        }

        /// <summary>
        /// Creates a new accelerator stream.
        /// </summary>
        /// <returns>The created accelerator stream.</returns>
        protected abstract AcceleratorStream CreateStreamInternal();

        /// <summary>
        /// Synchronizes pending operations.
        /// </summary>
        /// <remarks>
        /// On desktop backends (CPU, CUDA, OpenCL) this BLOCKS until all submitted work has
        /// finished. On the single-threaded browser backends (WebGPU, WebGL, Wasm) a synchronous
        /// wait is impossible (blocking the single Blazor thread would deadlock the very work it
        /// waits on), so this THROWS <see cref="System.NotSupportedException"/> - <c>await</c>
        /// <see cref="SynchronizeAsync"/> to wait, or call <see cref="Flush"/> to fire-and-forget
        /// submit the queued work without waiting. (Before 4.12.0 the browser form was a silent
        /// non-blocking flush, which let callers read stale data; it is now loud.)
        /// </remarks>
        public void Synchronize()
        {
            Bind(); SynchronizeInternal();
            ReleaseFinalizedObjects();
        }

        /// <summary>
        /// Synchronizes pending operations.
        /// </summary>
        protected abstract void SynchronizeInternal();

        /// <summary>
        /// Asynchronously synchronizes all pending operations on this accelerator.
        /// </summary>
        /// <returns>A task that completes once all submitted work has finished.</returns>
        /// <remarks>
        /// The default implementation simply runs the synchronous
        /// <see cref="Synchronize"/> and returns a completed task, which is correct
        /// for backends whose <see cref="Synchronize"/> blocks until the queue drains
        /// (CUDA, OpenCL, CPU). Single-threaded browser backends (Wasm, WebGPU,
        /// WebGL) cannot block-wait — their synchronous <see cref="Synchronize"/>
        /// throws — so they MUST override this to await their real drain (worker
        /// dispatch completion, queue.OnSubmittedWorkDone, GL fence). Algorithm and
        /// consumer code that needs a host-visible result after an unawaited dispatch
        /// must <c>await</c> this rather than calling the synchronous
        /// <see cref="Synchronize"/>, which throws on those backends.
        /// </remarks>
        public virtual Task SynchronizeAsync()
        {
            Synchronize();
            return Task.CompletedTask;
        }

        /// <summary>
        /// Informational capability flag: true if this accelerator's device-to-device buffer copies
        /// are DEFERRED (queue-ordered / enqueued) rather than completed immediately when sync
        /// <c>CopyFrom</c>/<c>CopyTo</c> returns. On the browser backends (Wasm/WebGPU/WebGL) a device
        /// copy is ordered after any producing kernel but does not finish synchronously - the bytes are
        /// guaranteed only after the next dependent dispatch or <c>SynchronizeAsync</c> (the single
        /// Blazor thread cannot block to wait). False on the desktop backends (CPU/CUDA/OpenCL), where
        /// a sync device copy completes immediately. Sync <c>CopyFrom</c> is ORDERED and correct on
        /// every backend (see <see cref="MemoryBuffer.CopyFromBufferOrdered"/>); this flag only tells a
        /// caller whether the bytes are guaranteed to have landed the instant the call returns (desktop)
        /// or at the next drain (browser). A caller that needs the copy completed before reading the
        /// destination on the host should use the async readback (<c>CopyToHostAsync</c>), which drains.
        /// </summary>
        public virtual bool RequiresAsyncDeviceCopy => false;

        /// <summary>
        /// Submits all pending work to the device WITHOUT waiting for it to finish.
        /// </summary>
        /// <remarks>
        /// This is the "start the work, do not wait" half of the synchronization surface
        /// (the wait half is <see cref="Synchronize"/> / <see cref="SynchronizeAsync"/>).
        /// On the desktop backends (CPU, CUDA, OpenCL) launched work is already submitted to
        /// the stream as it is enqueued, so this is a no-op. On the browser backends (WebGPU,
        /// WebGL, Wasm) dispatches are batched into a shared command encoder / worker queue;
        /// this submits that batch so the GPU starts executing, and returns immediately. It is
        /// the honestly-named replacement for the historical browser use of <see cref="Synchronize"/>
        /// as a non-blocking flush.
        ///
        /// <para>Submit is synchronous on every backend (desktop submit-as-enqueued, browser
        /// command-encoder / worker-queue submit, even a P2P backend's dispatch enqueue is a
        /// synchronous send), so <c>Flush</c> has no async counterpart - only WAIT
        /// (<see cref="SynchronizeAsync"/>) and host READ-back are asynchronous at the GPU
        /// boundary.</para>
        ///
        /// <para>When you need the work to have actually FINISHED (before a host readback, or
        /// before disposing buffers a pending dispatch references), use
        /// <see cref="SynchronizeAsync"/> instead - <c>Flush</c> only starts the work.</para>
        /// </remarks>
        public void Flush()
        {
            Bind(); FlushInternal();
        }

        /// <summary>
        /// Backend hook for <see cref="Flush"/>. The default submits the default stream's
        /// pending work (<see cref="AcceleratorStream.Flush"/>). All current backends submit
        /// synchronously.
        /// </summary>
        protected virtual void FlushInternal() => DefaultStream.Flush();

        /// <summary>
        /// Clears all internal caches.
        /// </summary>
        /// <param name="mode">The clear mode.</param>
        public override void ClearCache(ClearCacheMode mode)
        {
            lock (syncRoot)
            {
                Backend.ClearCache(mode);
                ClearKernelCache_SyncRoot();
                ClearLaunchCache_SyncRoot();
                base.ClearCache(mode);
            }
        }

        #endregion

        #region Allocation

        /// <summary>
        /// Allocates a buffer with the specified size in bytes on this accelerator.
        /// </summary>
        /// <param name="length">The number of elements to allocate.</param>
        /// <param name="elementSize">The size of a single element in bytes.</param>
        /// <returns>An allocated buffer on this accelerator.</returns>
        public MemoryBuffer AllocateRaw(long length, int elementSize) =>
            AllocateRaw(length, elementSize, 0);

        /// <summary>
        /// Allocates a buffer with the specified number of elements on this accelerator.
        /// </summary>
        /// <param name="length">The number of elements to allocate.</param>
        /// <param name="elementSize">The size of a single element in bytes.</param>
        /// <param name="bitsPerElement">
        /// Bits per logical element, or 0 to derive from <paramref name="elementSize"/> (whole-byte).
        /// Sub-byte packed types (4-bit Int4/Float4E2M1) pass 4 so the buffer packs 2 elements/byte.
        /// </param>
        /// <returns>An allocated buffer on this accelerator.</returns>
        public MemoryBuffer AllocateRaw(long length, int elementSize, int bitsPerElement)
        {
            if (length < 0)
                throw new ArgumentOutOfRangeException(nameof(length));
            if (elementSize < 1)
                throw new ArgumentOutOfRangeException(nameof(elementSize));

            // The bytes MemoryBuffer.LengthInBytes will report. Checked: a length * size past long.MaxValue is a
            // request no device can take, not a small or negative number to pass on.
            long bytes;
            try
            {
                bytes = bitsPerElement > 0
                    ? checked(length * bitsPerElement + 7) / 8
                    : checked(length * elementSize);
            }
            catch (OverflowException)
            {
                throw new BufferTooLargeException(AcceleratorType, Name, long.MaxValue, MaxBufferLengthInBytes);
            }
            // Refuse a buffer the device cannot hold or bind HERE, with both numbers. WebGPU accepted a 7.6 GB
            // createBuffer and failed every later bind group and submit instead (55 validation errors, LTX-Video
            // in SpawnGen, 2026-12-07); WebGL / Wasm failed at dispatch. Before the reclaim below: freeing memory
            // cannot make a too-large buffer fit.
            if (bytes > MaxBufferLengthInBytes)
                throw new BufferTooLargeException(AcceleratorType, Name, bytes, MaxBufferLengthInBytes);

            Bind();
            ReleaseFinalizedMemory();
            if (ReclaimRegistry == null)
                return TrackAllocation(AllocateRawInternal(length, elementSize, bitsPerElement));

            // Something on this accelerator holds memory it can give back: make room BEFORE allocating, since
            // a driver that spills to system RAM never fails the allocation (see MemoryPressure).
            MemoryPressure.BeforeAllocate(this, bytes);
            try
            {
                return TrackAllocation(AllocateRawInternal(length, elementSize, bitsPerElement));
            }
            catch (Exception)
            {
                // Not an exception filter: a filter runs before the backend's own finally blocks, so reclaiming
                // inside one could block on a lock the failed allocation still holds.
                if (!MemoryPressure.ReclaimAfterFailure(this, bytes))
                    throw;
            }
            return TrackAllocation(AllocateRawInternal(length, elementSize, bitsPerElement));
        }

        /// <summary>
        /// The bytes of the buffers allocated through this accelerator and not disposed yet (SpawnDev 5.4.50): what ILGPU
        /// itself holds on the device. Not counted: other processes or pages, buffers wrapped from elsewhere, and memory a
        /// backend allocates for itself (staging, uniform and arena buffers).
        /// </summary>
        public long AllocatedDeviceBytes => System.Threading.Interlocked.Read(ref allocatedDeviceBytes);

        private long allocatedDeviceBytes;
        private long? deviceMemoryBudgetBytes;

        /// <summary>
        /// How much device memory this application may hold on this accelerator, in bytes, or null (the default) for no
        /// budget (SpawnDev 5.4.50). Only CUDA and (on AMD) OpenCL can report free memory, so on WebGPU, WebGL, Wasm and the
        /// other backends the memory-pressure reclaim of <see cref="MemoryPressure"/> had nothing to measure against. With a
        /// budget set, <see cref="TryGetFreeMemory"/> answers budget minus <see cref="AllocatedDeviceBytes"/> there (and the
        /// smaller of that and the real number where the driver reports one), and the reclaim runs as it does on CUDA. Set
        /// it from what the application knows (a user setting on a browser); leave room for what this counter cannot see
        /// (the desktop, other tabs, buffers this accelerator did not allocate).
        /// </summary>
        public long? DeviceMemoryBudgetBytes
        {
            get => deviceMemoryBudgetBytes;
            set
            {
                if (value is < 0)
                    throw new ArgumentOutOfRangeException(nameof(value));
                deviceMemoryBudgetBytes = value;
                // the free-memory query may have been refused (no number) before the budget existed
                MemoryPressure.ResetMeasurement(this);
            }
        }

        private MemoryBuffer TrackAllocation(MemoryBuffer buffer)
        {
            long bytes = buffer.LengthInBytes;
            buffer.TrackedDeviceBytes = bytes;
            System.Threading.Interlocked.Add(ref allocatedDeviceBytes, bytes);
            return buffer;
        }

        internal void UntrackAllocation(long bytes) =>
            System.Threading.Interlocked.Add(ref allocatedDeviceBytes, -bytes);

        /// <summary>
        /// Counts what a buffer that changes its size in place holds more (or less, when negative) than before.
        /// </summary>
        internal void TrackChange(MemoryBuffer buffer, long bytes)
        {
            buffer.TrackedDeviceBytes += bytes;
            System.Threading.Interlocked.Add(ref allocatedDeviceBytes, bytes);
        }

        /// <summary>
        /// What <see cref="AllocateRaw(long, int, int)"/> does before the driver is asked for memory: releases what the
        /// garbage collector has found, and lets registered holders make room.
        /// </summary>
        internal void PrepareAllocation(long bytes)
        {
            ReleaseFinalizedMemory();
            if (ReclaimRegistry != null)
                MemoryPressure.BeforeAllocate(this, bytes);
        }

        /// <summary>
        /// Holders of reclaimable memory on this accelerator (see <see cref="MemoryPressure"/>); null until
        /// the first registration, which keeps allocation free of any extra work for everyone else.
        /// </summary>
        internal MemoryPressure.ReclaimRegistry? ReclaimRegistry;

        /// <summary>
        /// Streams of this accelerator currently recording a graph (CUDA stream capture). Memory-pressure
        /// reclaim stands down while it is non-zero: freeing memory during a Global-mode capture invalidates the
        /// capture and poisons the context.
        /// </summary>
        internal int ActiveStreamCaptures;

        /// <summary>
        /// Calls under way that ask or wait for all streams at once. The driver refuses them
        /// while a stream records, and the recording is lost, so neither begins during the
        /// other.
        /// </summary>
        private int callsForAllStreams;

        /// <summary>
        /// Called before a call that concerns all streams.
        /// </summary>
        /// <returns>
        /// False if a stream records: then do without. True:
        /// <see cref="EndCallForAllStreams"/> has to follow.
        /// </returns>
        internal bool TryBeginCallForAllStreams()
        {
            Interlocked.Increment(ref callsForAllStreams);
            if (Volatile.Read(ref ActiveStreamCaptures) == 0)
                return true;
            EndCallForAllStreams();
            return false;
        }

        /// <summary>
        /// Ends what <see cref="TryBeginCallForAllStreams"/> began.
        /// </summary>
        internal void EndCallForAllStreams() =>
            Interlocked.Decrement(ref callsForAllStreams);

        /// <summary>
        /// Called before a stream begins to record: waits for the calls that concern all
        /// streams. No new one begins from here on.
        /// </summary>
        internal void BeginStreamCapture()
        {
            Interlocked.Increment(ref ActiveStreamCaptures);
            var wait = new SpinWait();
            while (Volatile.Read(ref callsForAllStreams) != 0)
                wait.SpinOnce();
        }

        /// <summary>
        /// Free device memory to keep in reserve when reclaimers are registered, or null for
        /// <see cref="MemoryPressure.DefaultHeadroomBytes"/> (capped at 5% of the device's memory).
        /// </summary>
        public long? DeviceMemoryHeadroomBytes { get; set; }

        /// <summary>
        /// Reports how much device memory is free right now: the driver's number on backends that can tell (CUDA, and AMD
        /// OpenCL), and the rest of <see cref="DeviceMemoryBudgetBytes"/> where one is set (the smaller of the two). Returns
        /// false when there is neither.
        /// </summary>
        /// <param name="freeBytes">The free device memory in bytes.</param>
        public virtual bool TryGetFreeMemory(out long freeBytes) =>
            TryGetFreeBudget(out freeBytes);

        /// <summary>
        /// The part of <see cref="DeviceMemoryBudgetBytes"/> not allocated yet; false when no budget is set.
        /// </summary>
        protected bool TryGetFreeBudget(out long freeBytes)
        {
            if (deviceMemoryBudgetBytes is long budget)
            {
                freeBytes = Math.Max(0, budget - AllocatedDeviceBytes);
                return true;
            }
            freeBytes = 0;
            return false;
        }

        /// <summary>
        /// Combines a driver's free-memory number with the rest of the budget (the smaller one).
        /// </summary>
        protected long ClampFreeToBudget(long freeBytes) =>
            TryGetFreeBudget(out long budgetFree) ? Math.Min(freeBytes, budgetFree) : freeBytes;

        /// <summary>
        /// Allocates a buffer with the specified number of elements on this accelerator.
        /// </summary>
        /// <param name="length">The number of elements to allocate.</param>
        /// <param name="elementSize">The size of a single element in bytes.</param>
        /// <returns>An allocated buffer on this accelerator.</returns>
        protected abstract MemoryBuffer AllocateRawInternal(
            long length,
            int elementSize,
            int bitsPerElement);

        /// <summary>
        /// Allocates an n-D buffer with the specified number of elements on this
        /// accelerator times the total stride length.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <typeparam name="TExtent">The extent type of the buffer.</typeparam>
        /// <typeparam name="TStrideIndex">The buffer stride index type.</typeparam>
        /// <typeparam name="TStride">The buffer stride type.</typeparam>
        /// <param name="extent">The extent of the buffer.</param>
        /// <param name="stride">The buffer stride to use.</param>
        /// <returns>An allocated n-D buffer on this accelerator.</returns>
        public ArrayView<T> AllocateRaw<T, TExtent, TStrideIndex, TStride>(
            TExtent extent,
            TStride stride)
            where T : unmanaged
            where TExtent : struct, ILongIndex<TExtent, TStrideIndex>
            where TStrideIndex : struct, IIntIndex<TStrideIndex, TExtent>
            where TStride : struct, IStride<TStrideIndex, TExtent>
        {
            EnsureBlittable<T>();

            // Determine the appropriate length to allocate
            int elementSize = ArrayView<T>.ElementSize;
            long length = stride.ComputeBufferLength(extent);

            // Allocate an unsafe buffer (BitsPerElement packs sub-byte types like Int4 to 2/byte;
            // it equals elementSize*8 for every whole-byte type, so the byte size is unchanged).
            var buffer = AllocateRaw(length, elementSize, ArrayView<T>.BitsPerElement);
            return new ArrayView<T>(buffer, 0L, length);
        }

        /// <summary>
        /// Ensures that the specified type <typeparamref name="T"/> is blittable.
        /// </summary>
        /// <typeparam name="T">The type to test.</typeparam>
        /// <remarks>
        /// Kernels place the fields of a structure at their natural alignment. With a
        /// smaller Pack the host places them elsewhere, and a kernel read other bytes than
        /// the host had written.
        /// </remarks>
        private void EnsureBlittable<T>()
            where T : unmanaged
        {
            // Check for blittable types
            var typeContext = Context.TypeContext;
            var elementType = typeof(T);
            var typeInfo = typeContext.GetTypeInfo(elementType);
            if (typeInfo.IsBlittable)
            {
                if (!PackedStructure<T>.IsPacked ||
                    typeContext.CreateType(elementType).Size == Interop.SizeOf<T>())
                {
                    return;
                }
                throw new NotSupportedException(
                    string.Format(
                        ErrorMessages.NotSupportedStructureLayout,
                        elementType));
            }

            throw new NotSupportedException(
                string.Format(
                    RuntimeErrorMessages.NotSupportedNonBlittableType,
                    elementType.FullName));
        }

        /// <summary>
        /// Tells whether a structure, or one inside it, has a smaller packing than the
        /// default one.
        /// </summary>
        /// <typeparam name="T">The structure type.</typeparam>
        private static class PackedStructure<T>
            where T : unmanaged
        {
            public static readonly bool IsPacked = Test(typeof(T));

            [UnconditionalSuppressMessage("Trimming", "IL2070",
                Justification = TrimmingAnnotations.StructureLayout)]
            private static bool Test(Type type)
            {
                if (!type.IsValueType || type.IsPrimitive || type.IsEnum)
                    return false;
                if (type.StructLayoutAttribute?.Pack is 1 or 2 or 4)
                    return true;
                var fields = type.GetFields(
                    BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Instance);
                foreach (var field in fields)
                {
                    if (Test(field.FieldType))
                        return true;
                }
                return false;
            }
        }

        #endregion

        #region Occupancy

        /// <summary>
        /// Estimates the occupancy of the given kernel with the given group size of a
        /// single multiprocessor.
        /// </summary>
        /// <typeparam name="TIndex">The index type of the group dimension.</typeparam>
        /// <param name="kernel">The kernel used for the estimation.</param>
        /// <param name="groupDim">The group dimension.</param>
        /// <returns>
        /// The estimated occupancy in percent [0.0, 1.0] of a single multiprocessor.
        /// </returns>
        public float EstimateOccupancyPerMultiprocessor<TIndex>(
            Kernel kernel,
            TIndex groupDim)
            where TIndex : struct, IIndex =>
            EstimateOccupancyPerMultiprocessor(kernel, groupDim.GetIntSize());

        /// <summary>
        /// Estimates the occupancy of the given kernel with the given group size of a
        /// single multiprocessor.
        /// </summary>
        /// <param name="kernel">The kernel used for the estimation.</param>
        /// <param name="groupSize">The number of threads per group.</param>
        /// <returns>
        /// The estimated occupancy in percent [0.0, 1.0] of a single multiprocessor.
        /// </returns>
        public float EstimateOccupancyPerMultiprocessor(Kernel kernel, int groupSize) =>
            EstimateOccupancyPerMultiprocessor(kernel, groupSize, 0);

        /// <summary>
        /// Estimates the occupancy of the given kernel with the given group size of a
        /// single multiprocessor.
        /// </summary>
        /// <param name="kernel">The kernel used for the estimation.</param>
        /// <param name="groupSize">The number of threads per group.</param>
        /// <param name="dynamicSharedMemorySizeInBytes">
        /// The required dynamic shared-memory size in bytes.
        /// </param>
        /// <returns>
        /// The estimated occupancy in percent [0.0, 1.0] of a single multiprocessor.
        /// </returns>
        public float EstimateOccupancyPerMultiprocessor(
            Kernel kernel,
            int groupSize,
            int dynamicSharedMemorySizeInBytes)
        {
            var maxActiveGroups = EstimateMaxActiveGroupsPerMultiprocessor(
                kernel,
                groupSize,
                dynamicSharedMemorySizeInBytes);
            return (float)(maxActiveGroups * groupSize) / MaxNumThreadsPerGroup;
        }

        /// <summary>
        /// Estimates the maximum number of active groups per multiprocessor for the
        /// given kernel.
        /// </summary>
        /// <typeparam name="TIndex">The index type of the group dimension.</typeparam>
        /// <param name="kernel">The kernel used for the computation of the maximum
        /// number of active groups.</param>
        /// <param name="groupDim">The group dimension.</param>
        /// <returns>
        /// The maximum number of active groups per multiprocessor for the given kernel.
        /// </returns>
        public int EstimateMaxActiveGroupsPerMultiprocessor<TIndex>(
            Kernel kernel,
            TIndex groupDim)
            where TIndex : struct, IIndex =>
            EstimateMaxActiveGroupsPerMultiprocessor(kernel, groupDim.GetIntSize());

        /// <summary>
        /// Estimates the maximum number of active groups per multiprocessor for the
        /// given kernel.
        /// </summary>
        /// <param name="kernel">The kernel used for the computation of the maximum
        /// number of active groups.</param>
        /// <param name="groupSize">The number of threads per group.</param>
        /// <returns>
        /// The maximum number of active groups per multiprocessor for the given kernel.
        /// </returns>
        public int EstimateMaxActiveGroupsPerMultiprocessor(
            Kernel kernel,
            int groupSize) =>
            EstimateMaxActiveGroupsPerMultiprocessor(kernel, groupSize, 0);

        /// <summary>
        /// Estimates the maximum number of active groups per multiprocessor for the
        /// given kernel.
        /// </summary>
        /// <param name="kernel">The kernel used for the computation of the maximum
        /// number of active groups.</param>
        /// <param name="groupSize">The number of threads per group.</param>
        /// <param name="dynamicSharedMemorySizeInBytes">
        /// The required dynamic shared-memory size in bytes.
        /// </param>
        /// <returns>
        /// The maximum number of active groups per multiprocessor for the given kernel.
        /// </returns>
        public int EstimateMaxActiveGroupsPerMultiprocessor(
            Kernel kernel,
            int groupSize,
            int dynamicSharedMemorySizeInBytes)
        {
            if (kernel == null)
                throw new ArgumentNullException(nameof(kernel));
            if (groupSize < 1)
                throw new ArgumentNullException(nameof(groupSize));
            if (dynamicSharedMemorySizeInBytes < 0)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(dynamicSharedMemorySizeInBytes));
            }
            Bind();
            return EstimateMaxActiveGroupsPerMultiprocessorInternal(
                kernel,
                groupSize,
                dynamicSharedMemorySizeInBytes);
        }

        /// <summary>
        /// Estimates the maximum number of active groups per multiprocessor for the
        /// given kernel.
        /// </summary>
        /// <param name="kernel">The kernel used for the computation of the maximum
        /// number of active groups.</param>
        /// <param name="groupSize">The number of threads per group.</param>
        /// <param name="dynamicSharedMemorySizeInBytes">
        /// The required dynamic shared-memory size in bytes.
        /// </param>
        /// <remarks>
        /// Note that the arguments do not have to be verified since they are already
        /// verified.
        /// </remarks>
        /// <returns>
        /// The maximum number of active groups per multiprocessor for the given kernel.
        /// </returns>
        protected abstract int EstimateMaxActiveGroupsPerMultiprocessorInternal(
            Kernel kernel,
            int groupSize,
            int dynamicSharedMemorySizeInBytes);

        /// <summary>
        /// Estimates a group size to gain maximum occupancy on this device.
        /// </summary>
        /// <param name="kernel">The kernel used for the estimation.</param>
        /// <returns>
        /// An estimated group size to gain maximum occupancy on this device.
        /// </returns>
        public int EstimateGroupSize(Kernel kernel) =>
            EstimateGroupSize(kernel, 0, 0, out var _);

        /// <summary>
        /// Estimates a group size to gain maximum occupancy on this device.
        /// </summary>
        /// <param name="kernel">The kernel used for the estimation.</param>
        /// <param name="minGridSize">
        /// The minimum grid size to gain maximum occupancy on this device.
        /// </param>
        /// <returns>
        /// An estimated group size to gain maximum occupancy on this device.
        /// </returns>
        public int EstimateGroupSize(Kernel kernel, out int minGridSize) =>
            EstimateGroupSize(kernel, 0, 0, out minGridSize);

        /// <summary>
        /// Estimates a group size to gain maximum occupancy on this device.
        /// </summary>
        /// <param name="kernel">The kernel used for the estimation.</param>
        /// <param name="dynamicSharedMemorySizeInBytes">
        /// The required dynamic shared-memory size in bytes.
        /// </param>
        /// <param name="minGridSize">
        /// The minimum grid size to gain maximum occupancy on this device.
        /// </param>
        /// <returns>
        /// An estimated group size to gain maximum occupancy on this device.
        /// </returns>
        public int EstimateGroupSize(
            Kernel kernel,
            int dynamicSharedMemorySizeInBytes,
            out int minGridSize) =>
            EstimateGroupSize(
                kernel,
                dynamicSharedMemorySizeInBytes,
                0,
                out minGridSize);

        /// <summary>
        /// Estimates a group size to gain maximum occupancy on this device.
        /// </summary>
        /// <param name="kernel">The kernel used for the estimation.</param>
        /// <param name="computeSharedMemorySize">
        /// A callback to compute the required amount of shared memory in bytes for a
        /// given group size.
        /// </param>
        /// <param name="minGridSize">
        /// The minimum grid size to gain maximum occupancy on this device.
        /// </param>
        /// <returns>
        /// An estimated group size to gain maximum occupancy on this device.
        /// </returns>
        public int EstimateGroupSize(
            Kernel kernel,
            Func<int, int> computeSharedMemorySize,
            out int minGridSize) =>
            EstimateGroupSize(
                kernel,
                computeSharedMemorySize,
                0,
                out minGridSize);

        /// <summary>
        /// Estimates a group size to gain maximum occupancy on this device.
        /// </summary>
        /// <param name="kernel">The kernel used for the estimation.</param>
        /// <param name="computeSharedMemorySize">
        /// A callback to compute the required amount of shared memory in bytes for a
        /// given group size.
        /// </param>
        /// <param name="maxGroupSize">
        /// The maximum group-size limit on a single multiprocessor.
        /// </param>
        /// <param name="minGridSize">
        /// The minimum grid size to gain maximum occupancy on this device.
        /// </param>
        /// <returns>
        /// An estimated group size to gain maximum occupancy on this device.
        /// </returns>
        public int EstimateGroupSize(
            Kernel kernel,
            Func<int, int> computeSharedMemorySize,
            int maxGroupSize,
            out int minGridSize)
        {
            if (kernel == null)
                throw new ArgumentNullException(nameof(kernel));
            if (computeSharedMemorySize == null)
                throw new ArgumentNullException(nameof(computeSharedMemorySize));
            if (maxGroupSize < 0)
                throw new ArgumentOutOfRangeException(nameof(maxGroupSize));
            Bind();
            return EstimateGroupSizeInternal(
                kernel,
                computeSharedMemorySize,
                maxGroupSize,
                out minGridSize);
        }

        /// <summary>
        /// Estimates a group size to gain maximum occupancy on this device.
        /// </summary>
        /// <param name="kernel">The kernel used for the estimation.</param>
        /// <param name="computeSharedMemorySize">
        /// A callback to compute the required amount of shared memory in bytes for a
        /// given group size.
        /// </param>
        /// <param name="maxGroupSize">
        /// The maximum group-size limit on a single multiprocessor.
        /// </param>
        /// <param name="minGridSize">
        /// The minimum grid size to gain maximum occupancy on this device.
        /// </param>
        /// <remarks>
        /// Note that the arguments do not have to be verified since they are already
        /// verified.
        /// </remarks>
        /// <returns>
        /// An estimated group size to gain maximum occupancy on this device.
        /// </returns>
        protected abstract int EstimateGroupSizeInternal(
            Kernel kernel,
            Func<int, int> computeSharedMemorySize,
            int maxGroupSize,
            out int minGridSize);

        /// <summary>
        /// Estimates a group size to gain maximum occupancy on this device.
        /// </summary>
        /// <param name="kernel">The kernel used for the estimation.</param>
        /// <param name="dynamicSharedMemorySizeInBytes">
        /// The required dynamic shared-memory size in bytes.
        /// </param>
        /// <param name="maxGroupSize">
        /// The maximum group-size limit on a single multiprocessor.
        /// </param>
        /// <param name="minGridSize">
        /// The minimum grid size to gain maximum occupancy on this device.
        /// </param>
        /// <returns>
        /// An estimated group size to gain maximum occupancy on this device.
        /// </returns>
        public int EstimateGroupSize(
            Kernel kernel,
            int dynamicSharedMemorySizeInBytes,
            int maxGroupSize,
            out int minGridSize)
        {
            if (kernel == null)
                throw new ArgumentNullException(nameof(kernel));
            if (maxGroupSize < 0)
                throw new ArgumentOutOfRangeException(nameof(maxGroupSize));
            if (dynamicSharedMemorySizeInBytes < 0)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(dynamicSharedMemorySizeInBytes));
            }
            Bind();
            return EstimateGroupSizeInternal(
                kernel,
                dynamicSharedMemorySizeInBytes,
                maxGroupSize,
                out minGridSize);
        }

        /// <summary>
        /// Estimates a group size to gain maximum occupancy on this device.
        /// </summary>
        /// <param name="kernel">The kernel used for the estimation.</param>
        /// <param name="dynamicSharedMemorySizeInBytes">
        /// The required dynamic shared-memory size in bytes.
        /// </param>
        /// <param name="maxGroupSize">
        /// The maximum group-size limit on a single multiprocessor.
        /// </param>
        /// <param name="minGridSize">
        /// The minimum grid size to gain maximum occupancy on this device.
        /// </param>
        /// <remarks>
        /// Note that the arguments do not have to be verified since they are already
        /// verified.
        /// </remarks>
        /// <returns>
        /// An estimated group size to gain maximum occupancy on this device.
        /// </returns>
        protected abstract int EstimateGroupSizeInternal(
            Kernel kernel,
            int dynamicSharedMemorySizeInBytes,
            int maxGroupSize,
            out int minGridSize);

        #endregion

        #region IDevice

        /// <summary>
        /// Returns the type of the accelerator.
        /// </summary>
        public AcceleratorType AcceleratorType => Device.AcceleratorType;

        /// <summary>
        /// Returns the name of the device.
        /// </summary>
        public string Name => Device.Name;

        /// <summary>
        /// Returns the memory size in bytes.
        /// </summary>
        public long MemorySize => Device.MemorySize;

        /// <summary>
        /// The largest single buffer this accelerator can allocate AND bind to a kernel, in bytes (SpawnDev 5.4.66):
        /// <see cref="AllocateRaw(long, int, int)"/> and every Allocate1D/2D/3D throw <see cref="BufferTooLargeException"/>
        /// for a larger one before allocating anything. Plan tiles from this number. It starts as
        /// <see cref="Device.MaxBufferLengthInBytes"/> (per backend values there); WebGPU replaces it with the limits its
        /// GPUDevice was granted and Wasm caps it at the accelerator's linear memory. It is a per-buffer cap, not free
        /// memory: see <see cref="TryGetFreeMemory(out long)"/>.
        /// </summary>
        public long MaxBufferLengthInBytes { get; protected set; }

        /// <summary>
        /// Returns the max grid size.
        /// </summary>
        public Index3D MaxGridSize => Device.MaxGridSize;

        /// <summary>
        /// Returns the max group size.
        /// </summary>
        public Index3D MaxGroupSize => Device.MaxGroupSize;

        /// <summary>
        /// Returns the maximum number of threads in a group.
        /// </summary>
        public int MaxNumThreadsPerGroup => Device.MaxNumThreadsPerGroup;

        /// <summary>
        /// Returns the maximum number of shared memory per thread group in bytes.
        /// </summary>
        public int MaxSharedMemoryPerGroup => Device.MaxSharedMemoryPerGroup;

        /// <summary>
        /// Returns the maximum number of constant memory in bytes.
        /// </summary>
        public int MaxConstantMemory => Device.MaxConstantMemory;

        /// <summary>
        /// Return the warp size.
        /// </summary>
        public int WarpSize { get; protected set; }

        /// <summary>
        /// Returns the number of available multiprocessors.
        /// </summary>
        public int NumMultiprocessors => Device.NumMultiprocessors;

        /// <summary>
        /// Returns the maximum number of threads per multiprocessor.
        /// </summary>
        public int MaxNumThreadsPerMultiprocessor =>
            Device.MaxNumThreadsPerMultiprocessor;

        /// <summary>
        /// Returns the maximum number of threads of this accelerator.
        /// </summary>
        public int MaxNumThreads => Device.MaxNumThreads;

        /// <summary>
        /// Maximum number of storage buffer bindings per kernel dispatch.
        /// Each ArrayView parameter uses one binding. Scalar parameters are packed
        /// into a single buffer. Use structs to combine related data into fewer bindings.
        /// WebGPU: typically 8-10. CUDA/OpenCL/CPU: effectively unlimited.
        /// </summary>
        public virtual int MaxStorageBufferBindings => int.MaxValue;

        /// <summary>
        /// Returns the supported capabilities of this accelerator.
        /// </summary>
        public CapabilityContext Capabilities => Device.Capabilities;

        /// <summary>
        /// Prints device information to the given text writer.
        /// </summary>
        /// <param name="writer">The target text writer to write to.</param>
        public void PrintInformation(TextWriter writer) =>
            Device.PrintInformation(writer);

        #endregion

        #region Page Lock Scope

        /// <summary>
        /// Creates a page lock on the already pinned array.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="pinned">The already pinned array.</param>
        /// <param name="numElements">The number of elements in the array.</param>
        /// <returns>A page lock scope.</returns>
        /// <remarks>
        /// The array must already be pinned, otherwise the behaviour is undefined.
        /// </remarks>
        public unsafe PageLockScope<T> CreatePageLockFromPinned<T>(
            IntPtr pinned,
            long numElements)
            where T : unmanaged
        {
            if (numElements < 0L)
                throw new ArgumentOutOfRangeException(nameof(numElements));

            EnsureBlittable<T>();
            // CUDA registers the memory with cuMemHostRegister, which acts on the CALLING thread's current context: bind
            // first, as AllocateRaw / CreateStream / LoadKernel do, or a page lock made off the accelerator's creating
            // thread (a Task.Run read-ahead) throws "invalid device context". Test: CudaTests.Tests_PageLocked_*.
            Bind();
            ReleaseFinalizedMemory();
            return CreatePageLockFromPinnedInternal<T>(pinned, numElements);
        }

        /// <summary>
        /// Creates a page lock on the already pinned array.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="pinned">The already pinned array.</param>
        /// <returns>A page lock scope.</returns>
        /// <remarks>
        /// The array must already be pinned, otherwise the behaviour is undefined.
        /// </remarks>
        public unsafe PageLockScope<T> CreatePageLockFromPinned<T>(T[] pinned)
            where T : unmanaged
        {
            if (pinned is null)
                throw new ArgumentNullException(nameof(pinned));

            // The array is already pinned - "fixing" it to obtain the memory address.
            fixed (T* ptr = pinned)
            {
                return CreatePageLockFromPinned<T>(
                    new IntPtr(ptr),
                    pinned.Length);
            }
        }

        /// <summary>
        /// Creates a page lock on the already pinned array.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="pinned">The already pinned array.</param>
        /// <param name="numElements">The number of elements in the array.</param>
        /// <returns>A page lock scope.</returns>
        /// <remarks>
        /// The array must already be pinned, otherwise the behaviour is undefined.
        /// </remarks>
        protected abstract PageLockScope<T> CreatePageLockFromPinnedInternal<T>(
            IntPtr pinned,
            long numElements)
            where T : unmanaged;

        #endregion

        #region IDisposable

        /// <summary cref="DisposeBase.Dispose(bool)"/>
        protected sealed override void Dispose(bool disposing)
        {
            // Debug.Assert(NativePtr != IntPtr.Zero, "Invalid native pointer");

            // Dispose all accelerator extensions
            base.Dispose(disposing);

            // The main disposal functionality is locked to avoid parallel dispose
            // operations that can happen due to a parallel invocation of the .Net GC
            lock (syncRoot)
            {
                // Invoke the disposal event
                Disposed?.Invoke(this, EventArgs.Empty);

                // Bind the current instance
                Bind();

                // ⚠️ RELEASE THE CACHES, using ILGPU's own API. An Accelerator holds a compiled-kernel
                // cache and its Backend holds more; disposal released neither, so a disposed Accelerator
                // still owned every kernel it ever compiled. On desktop that is invisible - the object is
                // collected immediately - but a BROWSER Accelerator is rooted (MEASURED 2026-09-02:
                // accelAlive=N/N on all three browser lanes, 0/10 on desktop), so those caches are pinned
                // for the life of the page. Before the Backend is torn down, or clearing it would fault.
                try { ClearCache(ClearCacheMode.Everything); } catch { }

                // Dispose all child objects
                DisposeChildObjects_SyncRoot(disposing);

                // Dispose the accelerator instance
                DisposeAccelerator_SyncRoot(disposing);

                // Wait for the GC thread to terminate
                DisposeGC_SyncRoot();

                // Unbind the current accelerator and reset it to no accelerator
                OnUnbind();
                currentAccelerator = null;

                // Clear the native pointer
                NativePtr = IntPtr.Zero;

                // Commit all changes
                Thread.MemoryBarrier();
            }
        }

        /// <summary>
        /// Disposes this accelerator instance (synchronized with the current main
        /// synchronization object of this accelerator).
        /// </summary>
        /// <param name="disposing">
        /// True, if the method is not called by the finalizer.
        /// </param>
        protected abstract void DisposeAccelerator_SyncRoot(bool disposing);

        #endregion

        #region Object

        /// <summary>
        /// Returns the string representation of this accelerator.
        /// </summary>
        /// <returns>The string representation of this accelerator.</returns>
        public override string ToString() => Device.ToString();

        #endregion
    }
}
