// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2017-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: MemoryBuffer.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Resources;
using ILGPU.Runtime.CPU;
using System;
using System.Buffers;
using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;
using System.IO;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;

namespace ILGPU.Runtime
{
    /// <summary>
    /// Represents an abstract memory buffer that can be used in the scope of ILGPU
    /// runtime kernels.
    /// </summary>
    /// <remarks>Members of this class are not thread safe.</remarks>
    public abstract class MemoryBuffer : AcceleratorObject
    {
        #region Instance

        /// <summary>
        /// The bytes counted in <see cref="Accelerator.AllocatedDeviceBytes"/> for this buffer, 0 when it is not counted.
        /// </summary>
        internal long TrackedDeviceBytes;

        /// <summary>Takes this buffer out of <see cref="Accelerator.AllocatedDeviceBytes"/> (once).</summary>
        internal void UntrackDeviceBytes()
        {
            long bytes = System.Threading.Interlocked.Exchange(ref TrackedDeviceBytes, 0);
            if (bytes != 0)
                Accelerator?.UntrackAllocation(bytes);
        }

        /// <inheritdoc/>
        internal override bool HoldsMemory => true;

        /// <summary>
        /// Initializes this array view buffer.
        /// </summary>
        /// <param name="accelerator">The associated accelerator.</param>
        /// <param name="length">The length of this buffer.</param>
        /// <param name="elementSize">The element size.</param>
        protected MemoryBuffer(
            Accelerator accelerator,
            long length,
            int elementSize,
            int bitsPerElement = 0)
            : base(accelerator)
        {
            Init(length, elementSize, bitsPerElement);
        }

        /// <summary>
        /// Initializes the internal length properties.
        /// </summary>
        /// <param name="length">The length of this buffer.</param>
        /// <param name="elementSize">The element size.</param>
        /// <param name="bitsPerElement">
        /// The number of bits per logical element, or 0/negative to derive it from
        /// <paramref name="elementSize"/> (the normal whole-byte case). Sub-byte packed types
        /// (e.g. 4-bit Int4/Float4E2M1) pass 4 here so the buffer allocates the packed
        /// ceil(length * bits / 8) bytes instead of length * elementSize.
        /// </param>
        private void Init(long length, int elementSize, int bitsPerElement)
        {
            if (length < 0)
                throw new ArgumentOutOfRangeException(nameof(length));
            if (elementSize < 1)
                throw new ArgumentOutOfRangeException(nameof(elementSize));

            Length = length;
            ElementSize = elementSize;
            // Default (0/negative) = whole-byte storage: bits = elementSize * 8, so
            // LengthInBytes below collapses to the historical length * elementSize exactly.
            BitsPerElement = bitsPerElement > 0 ? bitsPerElement : elementSize * 8;
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the native pointer of this buffer.
        /// </summary>
        public IntPtr NativePtr { get; set; }

        /// <summary>
        /// Returns the length of this buffer.
        /// </summary>
        public long Length { get; private set; }

        /// <summary>
        /// Returns the element size.
        /// </summary>
        public int ElementSize { get; private set; }

        /// <summary>
        /// Returns the number of bits per logical element. Equals <see cref="ElementSize"/> * 8 for
        /// every whole-byte type; 4 for the sub-byte packed 4-bit types (Int4 / UInt4 / Float4E2M1),
        /// where two elements share a byte.
        /// </summary>
        public int BitsPerElement { get; private set; }

        /// <summary>
        /// Returns the length of this buffer in bytes. For whole-byte types this is
        /// <see cref="Length"/> * <see cref="ElementSize"/>; for sub-byte packed types it is the
        /// packed ceil(Length * BitsPerElement / 8) (e.g. a 4-bit buffer of N elements = ceil(N/2)).
        /// </summary>
        public long LengthInBytes => (Length * (long)BitsPerElement + 7) / 8;

        /// <summary>
        /// The device memory behind this buffer now: <see cref="LengthInBytes"/>, and less or a
        /// little more for a buffer that grows where it is
        /// (<see cref="Cuda.CudaGrowingBuffer1D{T}"/>).
        /// </summary>
        public virtual long HeldBytes => LengthInBytes;

        #endregion

        #region Methods

        /// <summary>
        /// Sets the contents of the current buffer to the given byte value.
        /// </summary>
        /// <param name="stream">The used accelerator stream.</param>
        /// <param name="value">The value to write into the memory buffer.</param>
        /// <param name="targetOffsetInBytes">The target offset in bytes.</param>
        /// <param name="length">The number of bytes to set.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void MemSet(
            AcceleratorStream stream,
            byte value,
            long targetOffsetInBytes,
            long length)
        {
            if (length == 0)
                return;
            var targetView = AsRawArrayView(targetOffsetInBytes, length);
            MemSet(stream, value, targetView);
        }

        /// <summary>
        /// Sets the contents of the current buffer to the given byte value.
        /// </summary>
        /// <param name="stream">The used accelerator stream.</param>
        /// <param name="value">The value to write into the memory buffer.</param>
        /// <param name="targetView">The raw target view of this buffer.</param>
        protected internal abstract void MemSet(
            AcceleratorStream stream,
            byte value,
            in ArrayView<byte> targetView);

        /// <summary>
        /// Copies elements from the current buffer to the target view.
        /// </summary>
        /// <param name="stream">The used accelerator stream.</param>
        /// <param name="sourceOffsetInBytes">The source offset in bytes.</param>
        /// <param name="targetView">The target view.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void CopyTo(
            AcceleratorStream stream,
            long sourceOffsetInBytes,
            in ArrayView<byte> targetView)
        {
            if (!targetView.IsValid)
                return;
            var sourceView = AsRawArrayView(
                sourceOffsetInBytes,
                targetView.LengthInBytes);
            CopyTo(stream, sourceView, targetView);
        }

        /// <summary>
        /// Copies elements from the current buffer to the target view.
        /// </summary>
        /// <param name="stream">The used accelerator stream.</param>
        /// <param name="sourceView">The source view of this buffer.</param>
        /// <param name="targetView">The target view.</param>
        protected internal abstract void CopyTo(
            AcceleratorStream stream,
            in ArrayView<byte> sourceView,
            in ArrayView<byte> targetView);

        /// <summary>
        /// Asynchronously copies a raw byte range of this buffer back to the host.
        /// </summary>
        /// <param name="stream">The used accelerator stream.</param>
        /// <param name="sourceOffsetInBytes">The source offset in bytes.</param>
        /// <param name="lengthInBytes">The number of bytes to read back.</param>
        /// <returns>A task producing the copied bytes.</returns>
        /// <remarks>
        /// This is the overridable async GPU-&gt;CPU readback hook. The default
        /// implementation drains with <see cref="AcceleratorStream.SynchronizeAsync"/>,
        /// performs the
        /// synchronous <see cref="CopyTo(AcceleratorStream, long, in ArrayView{byte})"/>,
        /// and then drains AGAIN before returning.
        /// <para>
        /// ⚠️ The second drain is the load-bearing one and it was missing. The first is a PRE-copy drain -
        /// it flushes what was already queued and says nothing about this readback - while a
        /// <c>CopyTo</c> issued on a stream is an asynchronous DMA on CUDA and OpenCL. Without the second
        /// the method handed back a still-zeroed array and unpinned the CPU buffer under an in-flight
        /// transfer. MEASURED on OpenCL: a 5,000-float stream in 4,096-byte chunks returned correct data
        /// for chunks 1-3 and zeros from the fourth on, intermittently and only under load. See the
        /// comment at the call site.
        /// </para>
        /// Browser backends MUST override
        /// this because their synchronous <see cref="CopyTo"/> either reads stale data
        /// before worker kernels finish (Wasm) or throws because synchronous GPU-&gt;CPU
        /// readback is impossible (WebGPU / WebGL); each provides a true async readback
        /// (SharedArrayBuffer read after drain, <c>mapAsync</c>, GL worker readback).
        /// Prefer the typed <c>ArrayView&lt;T&gt;.CopyToCPUAsync</c> extension over
        /// calling this directly.
        /// </remarks>
        protected internal virtual async Task<byte[]> CopyToRawAsync(
            AcceleratorStream stream,
            long sourceOffsetInBytes,
            long lengthInBytes)
        {
            if (lengthInBytes < 0)
                throw new ArgumentOutOfRangeException(nameof(lengthInBytes));

            // Real drain first. Overridden to a true async wait on browser backends;
            // offloads the blocking Synchronize on CUDA / OpenCL / CPU.
            await stream.SynchronizeAsync().ConfigureAwait(false);

            var result = new byte[lengthInBytes];
            if (lengthInBytes == 0)
                return result;

            // 🔴 PIN THE DESTINATION. `CPUMemoryBuffer.Create(Accelerator, ref result[0], ...)` resolves the
            // address with `Unsafe.AsPointer(ref value)`, which does NOT pin - and `result` is an ordinary
            // movable managed array. The OpenCL readback is enqueued NON-BLOCKING
            // (CLMemoryBuffer.CLCopy -> clEnqueueReadBuffer with blocking_read = CL_FALSE), so the DMA is
            // still in flight while this method awaits below - and an await is exactly where a GC can run
            // and COMPACT the heap. The transfer then lands on the old address and `result` is returned
            // untouched: a clean run of zeros.
            //
            // MEASURED on OpenCL: Tensor_CopyToStreamAsync_RoundTrip, 5,000 floats in 4 KiB chunks -
            //   "1024 of 5000 values wrong (1024 of them ZERO), first [2048] (chunk 2), last [3071]
            //    (chunk 2), chunks affected [2] of 5"
            // EXACTLY ONE chunk zeroed, with the chunks AFTER it correct. That shape is the proof: an
            // unfinished queue would corrupt the tail, and a bad offset would corrupt deterministically.
            // Only "the destination moved out from under one transfer" produces one clean zeroed chunk
            // surrounded by good ones.
            //
            // ⚠️ Both halves are required, and adding only the second made it WORSE. Awaiting the copy
            // without pinning widens the window in which the GC may move the buffer; pinning without
            // awaiting frees the pin while the DMA is still running. Pin, copy, wait, then unpin.
            var pin = System.Runtime.InteropServices.GCHandle.Alloc(
                result,
                System.Runtime.InteropServices.GCHandleType.Pinned);
            try
            {
                using var cpuBuffer = CPUMemoryBuffer.Create(
                    Accelerator,
                    pin.AddrOfPinnedObject(),
                    lengthInBytes,
                    sizeof(byte));
                CopyTo(stream, sourceOffsetInBytes, cpuBuffer.AsRawArrayView());

            // 🔴 WAIT FOR THE COPY ITSELF. The drain above is a PRE-copy drain: it flushes work queued
            // before this readback and says nothing about this readback. On CUDA / OpenCL a CopyTo issued
            // on a stream is an asynchronous DMA, so without this the method returned `result` - and
            // `using` unpinned the CPU buffer the DMA is still writing into - while the transfer was in
            // flight. The caller then read a freshly allocated, still-zeroed array.
            //
            // MEASURED 2026-09-03, OpenCL under full-sweep load:
            //   Tensor_CopyToStreamAsync_RoundTrip - "byte mismatch at [3072]: got 0, expected -55.31856"
            // 5,000 floats streamed in 4,096-byte chunks is 1,024 floats per chunk, and 3,072 is exactly
            // the start of the FOURTH chunk: chunks 1-3 won the race, 4-5 returned zeros. It passes when
            // run scoped, which is what an unsynchronised DMA looks like - it fails only when the device
            // is busy enough to still be working when the method returns.
            //
            // ⚠️ Zeros, not garbage, is the tell: the destination is a brand-new byte[], so a copy that
            // never landed reads as a clean run of 0 rather than as corruption. That is precisely the
            // failure mode that gets waved away as "a flake" - and it silently truncates any GPU->stream
            // save (a model export to OPFS, SpawnScene's tensor dump) with no error anywhere.
            //
            // The await must come BEFORE the return so it also precedes cpuBuffer's disposal and the pin
            // being freed: releasing memory that an in-flight DMA still targets is the same hazard one
            // step further on.
                await stream.SynchronizeAsync().ConfigureAwait(false);
            }
            finally
            {
                pin.Free();
            }
            return result;
        }

        /// <summary>
        /// The default chunk size (16 MiB) used by
        /// <see cref="CopyFromStreamRawAsync"/> and the
        /// <c>ArrayView&lt;T&gt;.CopyFromStreamAsync</c> extension when none is specified.
        /// Large enough to fully amortize the per-transfer fixed cost (browser JS interop,
        /// queue submit), small enough that a multi-GB upload never spikes a multi-GB
        /// intermediate allocation.
        /// </summary>
        public const int DefaultStreamChunkSizeInBytes = 16 * 1024 * 1024;

        /// <summary>
        /// Asynchronously streams <paramref name="lengthInBytes"/> bytes from a
        /// <see cref="Stream"/> into this buffer at <paramref name="targetOffsetInBytes"/>,
        /// in chunks, awaiting the source's async reads.
        /// </summary>
        /// <remarks>
        /// This is the overridable async Stream-&gt;GPU upload hook (the write-side mirror of
        /// <see cref="CopyToRawAsync"/>). The default implementation genuinely awaits
        /// <see cref="Stream.ReadExactlyAsync(Memory{byte}, CancellationToken)"/> into a pooled
        /// buffer and copies each chunk via <see cref="CopyFrom(AcceleratorStream, in ArrayView{byte}, long)"/>
        /// - so on CUDA / OpenCL / CPU a model streaming off disk or the network no longer blocks
        /// a thread on a synchronous read (unlike the older async paths that just wrapped a sync
        /// call). It is correct on every backend, including the browser backends via the managed
        /// hop. Browser backends override this to take a fast path when the source is a
        /// <c>SpawnDev.BlazorJS.Toolbox.IJSReadStream</c>: the data is read as a JS
        /// <c>Uint8Array</c> and uploaded via <c>IBrowserMemoryBuffer.CopyFromJS</c> without ever
        /// entering the .NET/WASM managed heap. Reads EXACTLY <paramref name="lengthInBytes"/>
        /// bytes - a stream that ends early throws <see cref="EndOfStreamException"/> (a truncated
        /// asset surfaces instead of silently zero-padding). Prefer the typed
        /// <c>ArrayView&lt;T&gt;.CopyFromStreamAsync</c> extension over calling this directly.
        /// </remarks>
        /// <param name="stream">The accelerator stream the chunk copies are issued on.</param>
        /// <param name="source">The byte source. Read sequentially from its current position.</param>
        /// <param name="targetOffsetInBytes">The destination byte offset within this buffer.</param>
        /// <param name="lengthInBytes">The exact number of bytes to read and upload.</param>
        /// <param name="chunkSizeInBytes">The per-chunk transfer size.</param>
        /// <param name="cancellationToken">Cancels the in-flight reads.</param>
        protected internal virtual async Task CopyFromStreamRawAsync(
            AcceleratorStream stream,
            Stream source,
            long targetOffsetInBytes,
            long lengthInBytes,
            int chunkSizeInBytes,
            CancellationToken cancellationToken)
        {
            if (source is null)
                throw new ArgumentNullException(nameof(source));
            if (lengthInBytes < 0)
                throw new ArgumentOutOfRangeException(nameof(lengthInBytes));
            if (chunkSizeInBytes <= 0)
                throw new ArgumentOutOfRangeException(nameof(chunkSizeInBytes));
            if (targetOffsetInBytes < 0 ||
                targetOffsetInBytes + lengthInBytes > LengthInBytes)
                throw new ArgumentOutOfRangeException(nameof(targetOffsetInBytes));
            if (lengthInBytes == 0)
                return;

            long remaining = lengthInBytes;
            long destOffset = targetOffsetInBytes;
            int bufferSize = (int)Math.Min((long)chunkSizeInBytes, remaining);
            byte[] chunk = ArrayPool<byte>.Shared.Rent(bufferSize);
            // Pinned for the whole upload: `CPUMemoryBuffer.Create(Accelerator, ref chunk[0], ...)` takes the address with
            // Unsafe.AsPointer, which does not pin, and the chunk is a movable array when it is small (see the readback
            // in CopyToRawAsync above for the same hazard measured).
            var pin = System.Runtime.InteropServices.GCHandle.Alloc(
                chunk,
                System.Runtime.InteropServices.GCHandleType.Pinned);
            try
            {
                while (remaining > 0)
                {
                    int want = (int)Math.Min((long)bufferSize, remaining);
                    // Reads exactly `want` bytes; throws EndOfStreamException on early EOF.
                    await source
                        .ReadExactlyAsync(chunk.AsMemory(0, want), cancellationToken)
                        .ConfigureAwait(false);
                    using var cpuBuffer = CPUMemoryBuffer.Create(
                        Accelerator,
                        pin.AddrOfPinnedObject(),
                        (long)want,
                        sizeof(byte));
                    CopyFrom(stream, cpuBuffer.AsRawArrayView(), destOffset);
                    // `chunk` is reused for the next read. A host-to-device copy may still be in flight (OpenCL enqueues a
                    // NON-blocking write; its spec requires the host memory to stay unchanged until it completes): without
                    // this wait a driver that reads late (AMD's, MEASURED on an RX 590 with 5.4.1) put later chunks' data
                    // into earlier places. No-op on the browser backends, which consume the host bytes immediately.
                    stream.EnsureHostCopyConsumed();
                    destOffset += want;
                    remaining -= want;
                }
            }
            finally
            {
                pin.Free();
                ArrayPool<byte>.Shared.Return(chunk);
            }
        }

        /// <summary>
        /// Asynchronously streams <paramref name="lengthInBytes"/> bytes of this buffer (starting at
        /// <paramref name="sourceOffsetInBytes"/>) OUT to a <see cref="Stream"/>, in chunks. The save-side
        /// mirror of <see cref="CopyFromStreamRawAsync"/>.
        /// </summary>
        /// <remarks>
        /// This is the overridable async GPU-&gt;Stream save hook. The default implementation reads each chunk
        /// back to the host via <see cref="CopyToRawAsync"/> (a real async GPU-&gt;CPU readback on every
        /// backend, including the browser ones) and writes it to <paramref name="target"/> via
        /// <see cref="Stream.WriteAsync(ReadOnlyMemory{byte}, CancellationToken)"/> - correct on every backend
        /// via the managed hop. Browser backends override this to take a fast path when the target is a
        /// <c>SpawnDev.BlazorJS.Toolbox.IJSWriteStream</c>: each chunk is read back as a JS <c>Uint8Array</c>
        /// and written via <c>IJSWriteStream.WriteUint8ArrayAsync</c> without ever entering the .NET/WASM
        /// managed heap. Writes EXACTLY <paramref name="lengthInBytes"/> bytes. Prefer the typed
        /// <c>ArrayView&lt;T&gt;.CopyToStreamAsync</c> extension over calling this directly.
        /// </remarks>
        /// <param name="stream">The accelerator stream the chunk readbacks are issued on.</param>
        /// <param name="target">The byte sink. Written sequentially from its current position.</param>
        /// <param name="sourceOffsetInBytes">The source byte offset within this buffer.</param>
        /// <param name="lengthInBytes">The exact number of bytes to read back and write.</param>
        /// <param name="chunkSizeInBytes">The per-chunk transfer size.</param>
        /// <param name="cancellationToken">Cancels the in-flight writes.</param>
        protected internal virtual async Task CopyToStreamRawAsync(
            AcceleratorStream stream,
            Stream target,
            long sourceOffsetInBytes,
            long lengthInBytes,
            int chunkSizeInBytes,
            CancellationToken cancellationToken)
        {
            if (target is null)
                throw new ArgumentNullException(nameof(target));
            if (lengthInBytes < 0)
                throw new ArgumentOutOfRangeException(nameof(lengthInBytes));
            if (chunkSizeInBytes <= 0)
                throw new ArgumentOutOfRangeException(nameof(chunkSizeInBytes));
            if (sourceOffsetInBytes < 0 ||
                sourceOffsetInBytes + lengthInBytes > LengthInBytes)
                throw new ArgumentOutOfRangeException(nameof(sourceOffsetInBytes));
            if (lengthInBytes == 0)
                return;

            long remaining = lengthInBytes;
            long srcOffset = sourceOffsetInBytes;
            while (remaining > 0)
            {
                int want = (int)Math.Min((long)chunkSizeInBytes, remaining);
                // Real async GPU->CPU readback (overridden to a true async wait on browser backends).
                byte[] chunk = await CopyToRawAsync(stream, srcOffset, want)
                    .ConfigureAwait(false);
                await target
                    .WriteAsync(chunk.AsMemory(0, want), cancellationToken)
                    .ConfigureAwait(false);
                srcOffset += want;
                remaining -= want;
            }
        }

        /// <summary>
        /// Copies elements from the source view to the current buffer.
        /// </summary>
        /// <param name="stream">The used accelerator stream.</param>
        /// <param name="sourceView">The source view.</param>
        /// <param name="targetOffsetInBytes">The target offset in bytes.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void CopyFrom(
            AcceleratorStream stream,
            in ArrayView<byte> sourceView,
            long targetOffsetInBytes)
        {
            if (!sourceView.IsValid)
                return;
            var targetView = AsRawArrayView(
                targetOffsetInBytes,
                sourceView.LengthInBytes);
            CopyFrom(stream, sourceView, targetView);
        }

        /// <summary>
        /// Copies elements from the source view to the current buffer.
        /// </summary>
        /// <param name="stream">The used accelerator stream.</param>
        /// <param name="sourceView">The source view.</param>
        /// <param name="targetView">The target view of this buffer.</param>
        protected internal abstract void CopyFrom(
            AcceleratorStream stream,
            in ArrayView<byte> sourceView,
            in ArrayView<byte> targetView);

        /// <summary>
        /// Copies data from the source buffer to this buffer.
        /// Override in derived classes (e.g., Wasm) to handle device-to-device
        /// copies where both buffers use non-native memory (SharedArrayBuffer).
        /// </summary>
        /// <param name="stream">The used accelerator stream.</param>
        /// <param name="sourceBuffer">The source memory buffer.</param>
        /// <param name="sourceOffsetInBytes">Byte offset within the source.</param>
        /// <param name="targetOffsetInBytes">Byte offset within this buffer.</param>
        /// <param name="lengthInBytes">Number of bytes to copy.</param>
        /// <summary>
        /// SYNCHRONOUS device-to-device buffer copy. Routes through <see cref="CopyFromBufferOrdered"/>
        /// so every backend maintains operation order WITHOUT requiring the caller to await:
        /// desktop (CPU/CUDA/OpenCL) copies immediately (already ordered on the stream); WebGPU/WebGL
        /// record a queue-ordered <c>CopyBufferToBuffer</c> after any producing dispatch; Wasm ENQUEUES
        /// the copy into its serialized work stream so it runs AFTER the producing kernel (the worker
        /// pool is not a single ordered queue, so an immediate copy would read stale data - the bug
        /// this routing fixes). In every case the copy is ordered; only WAITING for completion is async
        /// (<c>SynchronizeAsync</c> / a dependent dispatch), exactly like WebGPU. <c>CopyFromAsync</c>
        /// remains an optional convenience that drains the producer eagerly, but sync <c>CopyFrom</c>
        /// is now correct on browser too.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        protected internal void CopyFromBuffer(
            AcceleratorStream stream,
            MemoryBuffer sourceBuffer,
            long sourceOffsetInBytes,
            long targetOffsetInBytes,
            long lengthInBytes)
        {
            CopyFromBufferOrdered(
                stream, sourceBuffer, sourceOffsetInBytes, targetOffsetInBytes, lengthInBytes);
        }

        /// <summary>
        /// ORDER-PRESERVING device-to-device copy entry. The default performs the copy immediately via
        /// <see cref="CopyFromBufferCore"/> - correct for desktop (stream-ordered) and WebGPU/WebGL
        /// (their Core records a queue-ordered <c>CopyBufferToBuffer</c>). The Wasm backend overrides
        /// this to ENQUEUE the copy into its serialized work stream (so it runs after the producing
        /// kernel) instead of copying the SharedArrayBuffer immediately - the fix for the Wasm
        /// device-copy ordering race. Non-blocking on every backend: it never waits for completion (the
        /// single Blazor thread can't block); completion is observed at the next dependent dispatch or
        /// <c>SynchronizeAsync</c>. Host&lt;-&gt;device transfers (a CPU staging buffer on one side) are
        /// not a kernel-ordering race and copy immediately on every backend.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        protected internal virtual void CopyFromBufferOrdered(
            AcceleratorStream stream,
            MemoryBuffer sourceBuffer,
            long sourceOffsetInBytes,
            long targetOffsetInBytes,
            long lengthInBytes)
        {
            CopyFromBufferCore(
                stream, sourceBuffer, sourceOffsetInBytes, targetOffsetInBytes, lengthInBytes);
        }

        /// <summary>
        /// Immediate device-to-device copy for the async copy path AFTER it has drained the producing
        /// kernel (browser backends): calls <see cref="CopyFromBufferCore"/> directly, skipping the
        /// ordering that <see cref="CopyFromBufferOrdered"/> adds on Wasm (which enqueues the copy behind
        /// pending dispatches). Public so the <c>CopyFromAsync</c> extension (a different assembly) can
        /// reach it post-drain. Do not call it from synchronous code: on Wasm it would copy before a
        /// pending producer ran. Synchronous code uses <c>CopyFrom</c>, which is ordered on every backend.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void CopyFromBufferAfterDrain(
            AcceleratorStream stream,
            MemoryBuffer sourceBuffer,
            long sourceOffsetInBytes,
            long targetOffsetInBytes,
            long lengthInBytes) =>
            CopyFromBufferCore(
                stream, sourceBuffer, sourceOffsetInBytes, targetOffsetInBytes, lengthInBytes);

        /// <summary>
        /// The actual device-to-device copy. Override in derived classes (e.g., Wasm) to handle
        /// device-to-device copies where both buffers use non-native memory (SharedArrayBuffer).
        /// Reached via <see cref="CopyFromBufferOrdered"/> (the sync path; Wasm defers it behind pending
        /// dispatches) or the post-drain <see cref="CopyFromBufferAfterDrain"/> (browser async path).
        /// </summary>
        /// <param name="stream">The used accelerator stream.</param>
        /// <param name="sourceBuffer">The source memory buffer.</param>
        /// <param name="sourceOffsetInBytes">Byte offset within the source.</param>
        /// <param name="targetOffsetInBytes">Byte offset within this buffer.</param>
        /// <param name="lengthInBytes">Number of bytes to copy.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        protected internal virtual void CopyFromBufferCore(
            AcceleratorStream stream,
            MemoryBuffer sourceBuffer,
            long sourceOffsetInBytes,
            long targetOffsetInBytes,
            long lengthInBytes)
        {
            // Default: delegate to existing CopyFrom via ArrayView
            var sourceView = sourceBuffer.AsRawArrayView(
                sourceOffsetInBytes, lengthInBytes);
            CopyFrom(stream, sourceView, targetOffsetInBytes);
        }

        /// <summary>
        /// Returns a raw array view of the whole buffer.
        /// </summary>
        /// <returns>The raw array view.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public ArrayView<byte> AsRawArrayView() =>
            AsRawArrayView(0L, LengthInBytes);

        /// <summary>
        /// Returns a raw array view starting at the given byte offset.
        /// </summary>
        /// <param name="offsetInBytes">The raw offset in bytes.</param>
        /// <returns>The raw array view.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public ArrayView<byte> AsRawArrayView(long offsetInBytes) =>
            AsRawArrayView(offsetInBytes, LengthInBytes - offsetInBytes);

        /// <summary>
        /// Returns a raw array slice of the this buffer.
        /// </summary>
        /// <param name="offsetInBytes">The raw offset in bytes.</param>
        /// <param name="lengthInBytes">The raw length in bytes.</param>
        /// <returns></returns>
        public ArrayView<byte> AsRawArrayView(long offsetInBytes, long lengthInBytes)
        {
            if (offsetInBytes < 0)
                throw new ArgumentOutOfRangeException(nameof(offsetInBytes));
            if (LengthInBytes > 0 && offsetInBytes >= LengthInBytes)
                throw new ArgumentOutOfRangeException(nameof(offsetInBytes));
            if (lengthInBytes < 0 || offsetInBytes + lengthInBytes > LengthInBytes)
                throw new ArgumentOutOfRangeException(nameof(lengthInBytes));
            return new ArrayView<byte>(this, offsetInBytes, lengthInBytes);
        }

        /// <summary>
        /// Gets an array view that spans the given number of elements.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="offset">The offset.</param>
        /// <param name="length">The number of elements.</param>
        /// <returns>The created array view.</returns>
        public ArrayView<T> AsArrayView<T>(long offset, long length)
            where T : unmanaged
        {
            if (Interop.SizeOf<T>() != ElementSize)
            {
                throw new NotSupportedException(string.Format(
                    ErrorMessages.NotSupportedType,
                    nameof(T)));
            }
            if (Length > 0 && offset >= Length)
                throw new ArgumentOutOfRangeException(nameof(offset));
            if (offset + length > Length)
                throw new ArgumentOutOfRangeException(nameof(length));
            return new ArrayView<T>(this, offset, length);
        }

        #endregion
    }

    /// <summary>
    /// An abstract memory buffer based on a specific view type.
    /// </summary>
    /// <typeparam name="TView">The underlying view type.</typeparam>
    public interface IMemoryBuffer<in TView> : IContiguousArrayView
        where TView : struct, IArrayView
    {
        /// <summary>
        /// Sets the contents of the current buffer to the given byte value.
        /// </summary>
        /// <param name="stream">The used accelerator stream.</param>
        /// <param name="value">The value to write into the memory buffer.</param>
        /// <param name="targetOffsetInBytes">The target offset in bytes.</param>
        /// <param name="length">The number of bytes to set.</param>
        void MemSet(
            AcceleratorStream stream,
            byte value,
            long targetOffsetInBytes,
            long length);

        /// <summary>
        /// Copies elements from the current buffer to the target view.
        /// </summary>
        /// <param name="stream">The used accelerator stream.</param>
        /// <param name="sourceOffsetInBytes">The source offset in bytes.</param>
        /// <param name="targetView">The target view.</param>
        void CopyTo(
            AcceleratorStream stream,
            long sourceOffsetInBytes,
            in ArrayView<byte> targetView);

        /// <summary>
        /// Copies elements from the source view to the current buffer.
        /// </summary>
        /// <param name="stream">The used accelerator stream.</param>
        /// <param name="sourceView">The source view.</param>
        /// <param name="targetOffsetInBytes">The target offset in bytes.</param>
        void CopyFrom(
            AcceleratorStream stream,
            in ArrayView<byte> sourceView,
            long targetOffsetInBytes);
    }

    /// <summary>
    /// Represents an opaque memory buffer that can be used in the scope of ILGPU runtime
    /// kernels.
    /// </summary>
    /// <typeparam name="TView">The view type.</typeparam>
    /// <remarks>Members of this class are not thread safe.</remarks>
    [DebuggerDisplay("{View}")]
    public class MemoryBuffer<TView> : MemoryBuffer, IMemoryBuffer<TView>
        where TView : struct, IArrayView
    {
        #region Instance

        /// <summary>
        /// Initializes this memory buffer.
        /// </summary>
        /// <param name="accelerator">The associated accelerator.</param>
        /// <param name="view">The extent (number of elements).</param>
        protected internal MemoryBuffer(Accelerator accelerator, in TView view)
            // Inherit the packed bit-width from the underlying buffer (4 for the sub-byte 4-bit
            // types, ElementSize*8 otherwise) so this typed wrapper reports the same packed
            // LengthInBytes the raw buffer was allocated with.
            : base(accelerator, view.Length, view.ElementSize, view.Buffer?.BitsPerElement ?? 0)
        {
            View = view;
            NativePtr = Buffer?.NativePtr ?? IntPtr.Zero;
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the owned memory buffer instance.
        /// Public for GPU-to-GPU zero-copy operations (ILGPU buffer -> WebGPU vertex buffer).
        /// </summary>
        public MemoryBuffer Buffer => View.Buffer;

        /// <summary>
        /// Returns the same memory buffer instance.
        /// </summary>
        MemoryBuffer IArrayView.Buffer => Buffer;

        /// <summary>
        /// Returns the base offset 0.
        /// </summary>
        [SuppressMessage(
            "Design",
            "CA1033:Interface methods should be callable by child types",
            Justification = "We do not want to expose this implementation here.")]
        long IContiguousArrayView.Index => 0L;

        /// <summary>
        /// Returns the base offset 0.
        /// </summary>
        [SuppressMessage(
            "Design",
            "CA1033:Interface methods should be callable by child types",
            Justification = "We do not want to expose this implementation here.")]
        long IContiguousArrayView.IndexInBytes => 0L;

        /// <summary>
        /// Returns an array view that can access this buffer.
        /// </summary>
        public TView View { get; private set; }

        /// <summary>
        /// Returns true if this buffer has not been disposed.
        /// </summary>
        public bool IsValid => !IsDisposed;

        #endregion

        #region Methods

        /// <inheritdoc/>
        protected internal override void MemSet(
            AcceleratorStream stream,
            byte value,
            in ArrayView<byte> targetView) =>
            Buffer?.MemSet(stream, value, targetView);

        /// <inheritdoc/>
        protected internal override void CopyTo(
            AcceleratorStream stream,
            in ArrayView<byte> sourceView,
            in ArrayView<byte> targetView) =>
            Buffer?.CopyTo(stream, sourceView, targetView);

        /// <inheritdoc/>
        protected internal override void CopyFrom(
            AcceleratorStream stream,
            in ArrayView<byte> sourceView,
            in ArrayView<byte> targetView) =>
            Buffer?.CopyFrom(stream, sourceView, targetView);

        /// <summary>
        /// Returns an array view that can access this array.
        /// </summary>
        /// <returns>An array view that can access this array.</returns>
        public TView ToArrayView() => View;

        #endregion

        #region IDisposable

        /// <inheritdoc/>
        protected override void DisposeAcceleratorObject(bool disposing)
        {
            if (!disposing)
                return;

            // Null for a view without memory: the empty one, for example
            Buffer?.Dispose();
            NativePtr = default;
            View = default;
        }

        #endregion

        #region Operators

        /// <summary>
        /// Implicitly converts this buffer into an array view.
        /// </summary>
        /// <param name="buffer">The source buffer.</param>
        public static implicit operator TView(MemoryBuffer<TView> buffer) =>
            buffer.View;

        #endregion
    }
}
