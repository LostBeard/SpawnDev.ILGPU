using System.Diagnostics.CodeAnalysis;
using System;
// ---------------------------------------------------------------------------------------
//                               SpawnDev.ILGPU.WebGPU
//                 WebGPU Compute Library for Blazor WebAssembly
//
// File: WebGPUBuffer.cs
// ---------------------------------------------------------------------------------------

using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.ILGPU.WebGPU.Backend;
using System.Runtime.InteropServices;

namespace SpawnDev.ILGPU.WebGPU
{
    /// <summary>
    /// Represents a typed GPU memory buffer in WebGPU.
    /// </summary>
    public sealed class WebGPUBuffer<T> : IDisposable where T : unmanaged
    {
        #region Instance

        private static readonly GPUCommandBuffer[] _submitArray = new GPUCommandBuffer[1];

        /// <summary>Serial for buffer labels. Per closed generic, which is why the label carries T's name.</summary>
        private static int _labelSerial;

        /// <summary>This buffer's WebGPU label, so a destroy trace can name it. See WebGPUBackend.TraceBufferDestroy.</summary>
        private readonly string? _label;

        private GPUBuffer? _buffer;
        private bool _disposed;
        private readonly bool _ownsBuffer;

        /// <summary>
        /// Constructs a new WebGPU buffer.
        /// </summary>
        internal WebGPUBuffer(WebGPUNativeAccelerator accelerator, long length)
        {
            Accelerator = accelerator ?? throw new ArgumentNullException(nameof(accelerator));
            Length = length;
            ElementSize = Marshal.SizeOf<T>();
            LengthInBytes = length * ElementSize;
            _ownsBuffer = true;

            var device = accelerator.NativeDevice;
            if (device == null)
                throw new InvalidOperationException("GPU device not initialized");

            // Create GPU buffer (WebGPU requires size multiple of 4).
            // ⚠️ And a MINIMUM of 4 bytes, even for a zero-length allocation. An EMPTY tensor is legal -
            // ONNX uses one to say "no padding here", and a Slice can legitimately select nothing - but
            // WebGPU refuses to bind a zero-sized storage buffer ("Binding size for [Buffer] is zero",
            // against minBindingSize: 4) and the whole CommandBuffer becomes invalid. A 4-byte floor costs
            // nothing, keeps the buffer bindable, and changes no semantics: the VIEW still has length 0, so
            // no kernel reads or writes an element of it.
            var gpuSize = Math.Max(4L, WebGPUAlignment.AlignTo4(LengthInBytes));
            // ⚠️ LABEL EVERY BUFFER. Dawn reports a use-after-destroy as
            // "[Buffer (unlabeled)] used in submit while destroyed", which names neither the buffer nor
            // the kind of buffer, and the error arrives asynchronously at submit - long after the call
            // that destroyed it. A label is the ONLY identity that survives into that message. Pooled
            // scalar and coalesced param buffers were already labelled; the main storage allocation and
            // the readback staging buffer were not, which is exactly why the 2026-09-04 hunt for
            // "[Buffer (unlabeled)]" could not say which of them it was.
            _label = $"Storage#{System.Threading.Interlocked.Increment(ref _labelSerial)}:{gpuSize}B";
            var descriptor = new GPUBufferDescriptor
            {
                Label = _label,
                Size = (ulong)gpuSize,
                Usage = GPUBufferUsage.Storage | GPUBufferUsage.CopySrc | GPUBufferUsage.CopyDst,
                MappedAtCreation = false
            };

            _buffer = device.CreateBuffer(descriptor);
            _accountedBytes = gpuSize;
            TrackLive(_label, gpuSize, staging: false);
        }

        /// <summary>
        /// Constructs a non-owning wrapper around an externally-managed GPUBuffer.
        /// The buffer will NOT be destroyed when this instance is disposed.
        /// Both the external buffer and the accelerator must share the same GPUDevice.
        /// </summary>
        internal WebGPUBuffer(WebGPUNativeAccelerator accelerator, GPUBuffer externalBuffer, long length)
        {
            Accelerator = accelerator ?? throw new ArgumentNullException(nameof(accelerator));
            Length = length;
            ElementSize = Marshal.SizeOf<T>();
            LengthInBytes = length * ElementSize;
            _buffer = externalBuffer;
            _ownsBuffer = false;
        }


        #endregion

        #region Properties

        /// <summary>
        /// Returns the parent accelerator.
        /// </summary>
        public WebGPUNativeAccelerator Accelerator { get; }

        /// <summary>
        /// Returns the native GPU buffer.
        /// </summary>
        public GPUBuffer? NativeBuffer => _buffer;

        /// <summary>
        /// This buffer's WebGPU label, or null for a non-owning wrapper. Survives disposal, so a
        /// use-after-dispose can still name the buffer it is talking about.
        /// </summary>
        public string? Label => _label;

        /// <summary>True once <see cref="Dispose"/> has run and the native buffer is gone.</summary>
        public bool IsDisposed => _disposed;

        /// <summary>
        /// The stack that disposed this buffer, captured only when its label matched
        /// <see cref="WebGPUBackend.TraceBufferDestroy"/> at disposal time. Null otherwise.
        /// </summary>
        /// <remarks>
        /// RECORDED ON THE BUFFER rather than printed, so whoever DISCOVERS the use-after-dispose can
        /// report whoever CAUSED it, in the same message. A printed trace has to be correlated by eye
        /// against every other destroy in the run; carried on the object, the two halves of the bug
        /// arrive together.
        /// </remarks>
        public string? DestroyStack { get; private set; }

        /// <summary>
        /// Returns the number of elements.
        /// </summary>
        public long Length { get; }

        /// <summary>
        /// Returns the element size in bytes.
        /// </summary>
        public int ElementSize { get; }

        /// <summary>
        /// Returns the total size in bytes.
        /// </summary>
        public long LengthInBytes { get; }

        #endregion

        #region Methods

        /// <summary>
        /// Submits batched ILGPU dispatches before a host write. <c>queue.writeBuffer</c> executes on the
        /// queue timeline at the moment it is CALLED, while launched kernels sit in an unsubmitted command
        /// encoder until the batch flushes - so without this a kernel launched BEFORE the write would read
        /// the NEW bytes (write-after-read hazard). The ILGPU-layer CopyFromCPU path already flushed; these
        /// native entry points (CopyFromHost / CopyFromJS) did not, so the same upload was ordered
        /// differently depending on which API the caller used. Do NOT remove.
        /// </summary>
        private void FlushBeforeHostWrite() => Accelerator.FlushPendingCommands?.Invoke();

        /// <summary>
        /// Copies data from a host array to the GPU buffer.
        /// Data crosses the .NET/JS boundary. For browser backends, prefer
        /// <see cref="CopyFromJS(TypedArray, long)"/> when data is already in JS.
        /// </summary>
        [UnconditionalSuppressMessage("Trimming", "IL2091", Justification = global::ILGPU.Util.TrimmingAnnotations.UnmanagedElement)]
        public void CopyFromHost(T[] sourceArray, long targetOffset = 0)
        {
            if (_buffer == null)
                throw new ObjectDisposedException(nameof(WebGPUBuffer<T>));
            if (sourceArray.Length > Length - targetOffset)
                throw new ArgumentException("Source array is too large for the buffer");

            var queue = Accelerator.Queue;
            if (queue == null)
                throw new InvalidOperationException("GPU queue not available");

            // WebGPU writeBuffer requires the number of bytes to write to be a multiple of 4
            var copyBytes = sourceArray.Length * ElementSize;
            var paddedBytes = WebGPUAlignment.AlignTo4(copyBytes);
            ThrowIfNotNativeWritable(targetOffset * ElementSize, copyBytes);
            using var uint8Array = new Uint8Array((int)paddedBytes);
            uint8Array.Write(sourceArray);
            FlushBeforeHostWrite();
            queue.WriteBuffer(_buffer, (long)(targetOffset * ElementSize), uint8Array);
            // A host write cannot be replayed from a dispatch plan - see WebGPUDispatchPlan.HostWriteCount.
            WebGPUDispatchPlan.Recording?.NoteHostWrite(paddedBytes);
        }

        /// <summary>
        /// Copies data from a JS TypedArray directly to the GPU buffer without crossing into .NET.
        /// This is the zero-copy path for browser backends - data stays in JS/GPU land.
        /// Use this when data originates from JS (WebSocket, IndexedDB, fetch, etc.).
        /// The TypedArray is NOT disposed by this method - caller manages its lifetime.
        /// </summary>
        /// <param name="source">JS TypedArray (Uint8Array, Float32Array, Int32Array, etc.) containing the data.</param>
        /// <param name="targetByteOffset">Byte offset into the GPU buffer to write at.</param>
        public void CopyFromJS(TypedArray source, long targetByteOffset = 0)
        {
            if (_buffer == null)
                throw new ObjectDisposedException(nameof(WebGPUBuffer<T>));

            var queue = Accelerator.Queue;
            if (queue == null)
                throw new InvalidOperationException("GPU queue not available");

            ThrowIfNotNativeWritable(targetByteOffset, source.ByteLength, exactSize: true);
            FlushBeforeHostWrite();
            queue.WriteBuffer(_buffer, targetByteOffset, source);
            WebGPUDispatchPlan.Recording?.NoteHostWrite(source.ByteLength);
        }

        /// <summary>
        /// writeBuffer takes only a 4-byte-aligned offset and size, and a rejected write is silently DROPPED (it does not
        /// throw); a size padded up to 4 writes past the range. This low-level buffer has no stream to run the byte
        /// kernel that <c>WebGPUMemoryBuffer</c> uses for such ranges, so it refuses them loudly.
        /// </summary>
        /// <param name="byteOffset">Target byte offset.</param>
        /// <param name="byteCount">Number of payload bytes.</param>
        /// <param name="exactSize">True when the payload is written as-is (JS source): its size must itself be a multiple of 4.</param>
        private void ThrowIfNotNativeWritable(long byteOffset, long byteCount, bool exactSize = false)
        {
            long bufferBytes = Length * ElementSize;
            bool sizeOk = (byteCount & 3) == 0 || (!exactSize && byteOffset + byteCount == bufferBytes);
            if ((byteOffset & 3) != 0 || !sizeOk)
                throw new ArgumentException(
                    $"WebGPU can only write 4-byte-aligned ranges natively; [{byteOffset}, {byteOffset + byteCount}) of a {bufferBytes}-byte buffer is not one. " +
                    "Use ArrayView.CopyFromCPU or WebGPUMemoryBuffer.CopyFromJS, which handle any byte range.");
        }

        /// <summary>
        /// Copies data from a JS ArrayBuffer directly to the GPU buffer without crossing into .NET.
        /// This is the zero-copy path for browser backends - data stays in JS/GPU land.
        /// Use this when data originates from JS (WebSocket, IndexedDB, fetch, etc.).
        /// The ArrayBuffer is NOT disposed by this method - caller manages its lifetime.
        /// </summary>
        /// <param name="source">JS ArrayBuffer containing the data.</param>
        /// <param name="targetByteOffset">Byte offset into the GPU buffer to write at.</param>
        public void CopyFromJS(ArrayBuffer source, long targetByteOffset = 0)
        {
            if (_buffer == null)
                throw new ObjectDisposedException(nameof(WebGPUBuffer<T>));

            var queue = Accelerator.Queue;
            if (queue == null)
                throw new InvalidOperationException("GPU queue not available");

            ThrowIfNotNativeWritable(targetByteOffset, source.ByteLength, exactSize: true);
            FlushBeforeHostWrite();
            queue.WriteBuffer(_buffer, targetByteOffset, source);
            WebGPUDispatchPlan.Recording?.NoteHostWrite(source.ByteLength);
        }

        /// <summary>
        /// Awaits the GPU→CPU readback map (<c>staging.MapAsync(Read)</c>), timing the wait into
        /// <see cref="WebGPUBackend.ProfileReadbackWaitMs"/> when <see cref="WebGPUBackend.EnableDispatchProfiling"/>
        /// is on. This is the readback GPU-wait surface — distinct from <c>SynchronizeAsync</c>'s
        /// <c>OnSubmittedWorkDone</c> drain — so a profiled step accounts for ALL GPU-wait, not just the sync
        /// drain (a decode whose wait hides here reads ~0 in <see cref="WebGPUBackend.ProfileSyncWaitMs"/>).
        /// </summary>
        /// <remarks>
        /// The readback is the fence (callers do not <c>SynchronizeAsync</c> before it), so it is also where a shader that failed
        /// validation must surface: an invalid pipeline only WARNS in the browser console, the launch returns, the kernel does
        /// nothing, and without this check the readback returned the buffer's old contents as if they were the result
        /// (SpawnDev.ILGPU.ML face decode, Tuvok 2026-11-01). Same drain + throw as <c>SynchronizeAsync</c>; the staging buffer
        /// is unmapped before throwing so the next readback can map it.
        /// </remarks>
        private async Task ProfiledMapReadAsync(GPUBuffer stagingBuffer, long bytes)
        {
            if (WebGPUBackend.EnableDispatchProfiling)
            {
                WebGPUBackend.ProfileReadbackBytes += bytes;
                var profSw = System.Diagnostics.Stopwatch.StartNew();
                await stagingBuffer.MapAsync(GPUMapMode.Read);
                WebGPUBackend.ProfileReadbackWaitMs += profSw.Elapsed.TotalMilliseconds;
                WebGPUBackend.ProfileReadbackWaitCount++;
            }
            else
            {
                await stagingBuffer.MapAsync(GPUMapMode.Read);
            }
            await Accelerator.DrainShaderChecksAsync();
            try { Accelerator.ThrowIfGpuErrors(); }
            catch { stagingBuffer.Unmap(); throw; }
        }

        /// <summary>
        /// Copies data from the GPU buffer to a host array asynchronously.
        /// Allocates and returns a new T[] array.
        /// For hot-path rendering loops, prefer the overload that accepts a destination array
        /// to avoid per-call allocations.
        /// </summary>
        public async Task<T[]> CopyToHostAsync(long sourceOffset = 0, long? length = null)
        {
            var copyLength = length ?? Length - sourceOffset;
            var result = new T[copyLength];
            await CopyToHostAsync(result, sourceOffset, copyLength);
            return result;
        }

        // Cached staging buffer for zero-allocation readback
        private GPUBuffer? _cachedStagingBuffer;
        private long _cachedStagingSize;

        /// <summary>
        /// The 4-byte-aligned window that holds <paramref name="byteCount"/> bytes at <paramref name="byteOffset"/>.
        /// <c>copyBufferToBuffer</c> rejects an offset or size that is not a multiple of 4, and the rejection only
        /// invalidates the command buffer: the copy is dropped and the staging buffer keeps whatever it held, so a
        /// readback at an odd byte offset returned stale bytes with no exception (SpawnDev.Codecs, 2026-10-23: a
        /// WebP ALPH byte, a VP8 frame tag, poison-tail checks). Copy the aligned window and read from
        /// <c>lead</c>. The window never passes the buffer's end: buffers are allocated padded to 4 bytes.
        /// </summary>
        private static (long AlignedOffset, int Lead, long WindowBytes) AlignedWindow(long byteOffset, long byteCount)
        {
            long alignedOffset = byteOffset & ~3L;
            int lead = (int)(byteOffset - alignedOffset);
            return (alignedOffset, lead, WebGPUAlignment.AlignTo4(lead + byteCount));
        }

        /// <summary>
        /// Copies GPU data into a caller-provided array, reusing a cached staging buffer.
        /// This is the zero-allocation hot path — no GPU buffer or .NET array allocation per call.
        /// The staging buffer is created once and reused for subsequent calls of the same or smaller size.
        /// </summary>
        /// <param name="destination">Pre-allocated array to receive the data. Must have enough space for count elements.</param>
        /// <param name="sourceOffset">Offset in elements from the start of the GPU buffer.</param>
        /// <param name="count">Number of elements to copy. If null, copies as many as will fit in destination.</param>
        /// <returns>Number of elements actually copied.</returns>
        [UnconditionalSuppressMessage("Trimming", "IL2091", Justification = global::ILGPU.Util.TrimmingAnnotations.UnmanagedElement)]
        public async Task<long> CopyToHostAsync(T[] destination, long sourceOffset = 0, long? count = null)
        {
            if (_buffer == null)
                throw new ObjectDisposedException(nameof(WebGPUBuffer<T>));

            var copyLength = count ?? Math.Min(destination.Length, Length - sourceOffset);
            if (copyLength <= 0) return 0;

            var copyBytes = copyLength * ElementSize;
            var (sourceByteOffset, lead, paddedBytes) = AlignedWindow(sourceOffset * ElementSize, copyBytes);

            if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPU] CopyToHostAsync: SourceOffset={sourceOffset}, Length={copyLength} elements");

            var device = Accelerator.NativeDevice;
            if (device == null)
                throw new InvalidOperationException("GPU device not initialized");

            // Ensure cached staging buffer is large enough (created once, reused)
            // WebGPU CopyBufferToBuffer requires copy size to be a multiple of 4
            if (_cachedStagingBuffer == null || _cachedStagingSize < paddedBytes)
            {
                ReleaseStaging();

                var stagingDescriptor = new GPUBufferDescriptor
                {
                    Label = $"Staging#{System.Threading.Interlocked.Increment(ref _labelSerial)}:{paddedBytes}B",
                    Size = (ulong)paddedBytes,
                    Usage = GPUBufferUsage.CopyDst | GPUBufferUsage.MapRead,
                    MappedAtCreation = false
                };
                _cachedStagingBuffer = device.CreateBuffer(stagingDescriptor);
                _cachedStagingSize = paddedBytes;
                _stagingLabel = stagingDescriptor.Label;
                TrackLive(_stagingLabel, _cachedStagingSize, staging: true);
            }

            // Flush pending ILGPU kernel dispatches before copying
            Accelerator.FlushPendingCommands?.Invoke();

            // Copy from GPU buffer to cached staging buffer (size must be multiple of 4)
            using var encoder = device.CreateCommandEncoder();
            encoder.CopyBufferToBuffer(_buffer, (ulong)sourceByteOffset, _cachedStagingBuffer, 0, (ulong)paddedBytes);
            using var commandBuffer = encoder.Finish();
            _submitArray[0] = commandBuffer;
            Accelerator.Queue?.Submit(_submitArray);

            // Map, read into caller's destination array, unmap
            await ProfiledMapReadAsync(_cachedStagingBuffer, paddedBytes);
            // The mapped-range ArrayBuffer wrapper holds a JS slot and must be released, or every
            // readback leaks one (the sibling CopyToHostUint8ArrayAsync path already does this).
            using var mappedRange = _cachedStagingBuffer.GetMappedRange();
            if (mappedRange != null)
            {
                using var uint8Array = new Uint8Array(mappedRange, lead, (int)copyBytes);
                uint8Array.Read(0, destination, 0, copyLength);
            }
            _cachedStagingBuffer.Unmap();

            if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPU] CopyToHostAsync: Finished");

            return copyLength;
        }

        /// <summary>
        /// Copies GPU data into a caller-provided array, reusing a cached staging buffer.
        /// This is the zero-allocation hot path — no GPU buffer or .NET array allocation per call.
        /// The staging buffer is created once and reused for subsequent calls of the same or smaller size.
        /// </summary>
        /// <param name="sourceByteOffset">Offset in bytes from the start of the GPU buffer.</param>
        /// <param name="copyBytes">Number of bytes to copy. If null, copies as many as will fit in destination.</param>
        /// <returns>Number of elements actually copied.</returns>
        public async Task<Uint8Array> CopyToHostUint8ArrayAsync(long sourceByteOffset = 0, long? copyBytes = null)
        {
            if (_buffer == null)
                throw new ObjectDisposedException(nameof(Buffer));

            copyBytes ??= Length * ElementSize - sourceByteOffset;
            if (copyBytes <= 0) return new Uint8Array();

            var (alignedSourceOffset, lead, paddedBytes) = AlignedWindow(sourceByteOffset, copyBytes.Value);

            if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPU] CopyToHostUint8ArrayAsync: SourceByteOffset={sourceByteOffset}, CopyBytes={copyBytes} elements");

            var device = Accelerator.NativeDevice;
            if (device == null)
                throw new InvalidOperationException("GPU device not initialized");

            // Ensure cached staging buffer is large enough (created once, reused)
            if (_cachedStagingBuffer == null || _cachedStagingSize < paddedBytes)
            {
                ReleaseStaging();

                var stagingDescriptor = new GPUBufferDescriptor
                {
                    Label = $"Staging#{System.Threading.Interlocked.Increment(ref _labelSerial)}:{paddedBytes}B",
                    Size = (ulong)paddedBytes,
                    Usage = GPUBufferUsage.CopyDst | GPUBufferUsage.MapRead,
                    MappedAtCreation = false
                };
                _cachedStagingBuffer = device.CreateBuffer(stagingDescriptor);
                _cachedStagingSize = paddedBytes;
                _stagingLabel = stagingDescriptor.Label;
                TrackLive(_stagingLabel, _cachedStagingSize, staging: true);
            }

            // Flush pending ILGPU kernel dispatches before copying
            Accelerator.FlushPendingCommands?.Invoke();

            // Copy from GPU buffer to cached staging buffer (size must be multiple of 4)
            using var encoder = device.CreateCommandEncoder();
            encoder.CopyBufferToBuffer(_buffer, (ulong)alignedSourceOffset, _cachedStagingBuffer, 0, (ulong)paddedBytes);
            using var commandBuffer = encoder.Finish();
            _submitArray[0] = commandBuffer;
            Accelerator.Queue?.Submit(_submitArray);

            // Map, read into caller's destination array, unmap
            await ProfiledMapReadAsync(_cachedStagingBuffer, paddedBytes);
            Uint8Array result = default!;
            try
            {
                using var mappedRange = _cachedStagingBuffer.GetMappedRange();
                if (mappedRange != null)
                {
                    // Must copy the data out of the mapped range before unmapping, as the mapped range becomes invalid after unmap
                    // Slice to actual requested size (paddedBytes may be larger for alignment)
                    // Slice() returns a NEW ArrayBuffer holding its own JS slot; the Uint8Array copies
                    // the reference, so the intermediate must be released or it leaks per readback.
                    using var sliced = mappedRange.Slice(lead, lead + (int)copyBytes.Value);
                    result = new Uint8Array(sliced);
                }
            }
            finally
            {
                _cachedStagingBuffer.Unmap();
            }

            if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPU] CopyToHostAsync: Finished");

            return result ?? new Uint8Array();
        }

        /// <summary>
        /// Copies GPU data into a caller-provided array of a different element type,
        /// reusing a cached staging buffer. The data is reinterpreted as TDest elements.
        /// This is used by extension methods where the native buffer is byte-typed
        /// but the caller wants to read as a different struct type (e.g., uint, float).
        /// </summary>
        /// <typeparam name="TDest">The destination element type.</typeparam>
        /// <param name="destination">Pre-allocated array to receive the data.</param>
        /// <param name="sourceOffset">Offset in TDest elements from the start of the GPU buffer.</param>
        /// <param name="count">Number of TDest elements to copy.</param>
        /// <param name="destElementSize">Size of TDest in bytes (Marshal.SizeOf&lt;TDest&gt;()).</param>
        /// <returns>Number of TDest elements actually copied.</returns>
        [UnconditionalSuppressMessage("Trimming", "IL2091", Justification = global::ILGPU.Util.TrimmingAnnotations.UnmanagedElement)]
        public async Task<long> CopyToHostAsync<TDest>(TDest[] destination, long sourceOffset, long count, int destElementSize) where TDest : struct
        {
            if (_buffer == null)
                throw new ObjectDisposedException(nameof(WebGPUBuffer<T>));

            if (count <= 0) return 0;

            var copyBytes = count * destElementSize;
            var (sourceByteOffset, lead, paddedBytes) = AlignedWindow(sourceOffset * destElementSize, copyBytes);

            if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPU] CopyToHostAsync<{typeof(TDest).Name}>: SourceOffset={sourceOffset}, Length={count} elements, ByteSize={copyBytes}");

            var device = Accelerator.NativeDevice;
            if (device == null)
                throw new InvalidOperationException("GPU device not initialized");

            // Ensure cached staging buffer is large enough (created once, reused)
            if (_cachedStagingBuffer == null || _cachedStagingSize < paddedBytes)
            {
                ReleaseStaging();

                var stagingDescriptor = new GPUBufferDescriptor
                {
                    Label = $"Staging#{System.Threading.Interlocked.Increment(ref _labelSerial)}:{paddedBytes}B",
                    Size = (ulong)paddedBytes,
                    Usage = GPUBufferUsage.CopyDst | GPUBufferUsage.MapRead,
                    MappedAtCreation = false
                };
                _cachedStagingBuffer = device.CreateBuffer(stagingDescriptor);
                _cachedStagingSize = paddedBytes;
                _stagingLabel = stagingDescriptor.Label;
                TrackLive(_stagingLabel, _cachedStagingSize, staging: true);
            }

            // Flush pending ILGPU kernel dispatches before copying
            Accelerator.FlushPendingCommands?.Invoke();

            // Copy from GPU buffer to cached staging buffer (size must be multiple of 4)
            using var encoder = device.CreateCommandEncoder();
            encoder.CopyBufferToBuffer(_buffer, (ulong)sourceByteOffset, _cachedStagingBuffer, 0, (ulong)paddedBytes);
            using var commandBuffer = encoder.Finish();
            _submitArray[0] = commandBuffer;
            Accelerator.Queue?.Submit(_submitArray);

            // Map, read as TDest into destination array, unmap
            await ProfiledMapReadAsync(_cachedStagingBuffer, paddedBytes);
            using var mappedRange = _cachedStagingBuffer.GetMappedRange();
            if (mappedRange != null)
            {
                using var uint8Array = new Uint8Array(mappedRange, lead, (int)copyBytes);
                uint8Array.Read(0, destination, 0, count);
            }
            _cachedStagingBuffer.Unmap();

            if (WebGPUBackend.VerboseLogging) WebGPUBackend.Log($"[WebGPU] CopyToHostAsync<{typeof(TDest).Name}>: Finished");

            return count;
        }

        /// <summary>
        /// Fills the buffer with a value.
        /// </summary>
        public void Fill(T value)
        {
            var data = new T[Length];
            System.Array.Fill(data, value);
            CopyFromHost(data);
        }

        /// <inheritdoc/>
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;

            ReleaseStaging();

            // Only destroy the underlying GPUBuffer if we own it.
            // Non-owning instances (wrapping external buffers) must not destroy the buffer.
            if (_ownsBuffer)
            {
                // DIAGNOSTIC: WHO destroyed it. Dawn reports a use-after-destroy asynchronously, at the
                // next submit, so the throwing stack belongs to an innocent caller - the destroy site is
                // the fact worth having, and nothing else records it. Set
                // WebGPUBackend.TraceBufferDestroy to a label substring (or "*") to print it.
                var trace = WebGPUBackend.TraceBufferDestroy;
                if (!string.IsNullOrEmpty(trace))
                {
                    var lbl = _label ?? "(unlabeled)";
                    if (trace == "*" || lbl.Contains(trace, StringComparison.Ordinal))
                        DestroyStack = Environment.StackTrace;   // recorded, not printed - see DestroyStack
                }
                _buffer?.Destroy();
                _buffer?.Dispose();
                if (_accountedBytes > 0) { UntrackLive(_label, _accountedBytes, staging: false); _accountedBytes = 0; }
            }
            _buffer = null;
        }

        // ---- live-memory accounting (WebGPUBufferAccounting holds the process-wide registry) ----
        long _accountedBytes;
        string? _stagingLabel;

        void ReleaseStaging()
        {
            if (_cachedStagingBuffer == null) return;
            _cachedStagingBuffer.Destroy();
            _cachedStagingBuffer.Dispose();
            _cachedStagingBuffer = null;
            if (_stagingLabel != null) { UntrackLive(_stagingLabel, _cachedStagingSize, staging: true); _stagingLabel = null; }
        }

        static void TrackLive(string label, long bytes, bool staging) => WebGPUBufferAccounting.Track(label, bytes, staging);
        static void UntrackLive(string label, long bytes, bool staging) => WebGPUBufferAccounting.Untrack(label, bytes, staging);

        #endregion
    }

    /// <summary>
    /// Process-wide live-memory accounting for WebGPU buffers: every OWNED storage buffer and every cached readback
    /// staging buffer of every <see cref="WebGPUBuffer{T}"/>, by label, so a caller can ask what is actually resident
    /// (nvidia-smi only shows the GPU process's pooled high-water mark). Non-generic on purpose: statics on the
    /// generic buffer class would be one registry per element type.
    /// Added 2026-09-27: SpawnScene's GPU process held ~4.7 GB above baseline after a depth cascade and training later
    /// lost the device at an allocation; "whose buffers are those" had no answer.
    /// </summary>
    public static class WebGPUBufferAccounting
    {
        static readonly object _lock = new();
        static readonly Dictionary<string, long> _live = new(StringComparer.Ordinal);
        static readonly Dictionary<string, string> _siteOf = new(StringComparer.Ordinal);
        static long _storageBytes, _stagingBytes, _peak;

        /// <summary>
        /// The most that was held at one time since the start or <see cref="ResetPeak"/>, buffers and staging buffers, <see cref="DestroyedBytes"/> included: what a device with little memory has to bear (an iPhone ends the page).
        /// </summary>
        public static long PeakBytes { get { lock (_lock) return Math.Max(_peak, _storageBytes + _stagingBytes + DestroyedBytes); } }

        /// <summary><see cref="PeakBytes"/> counts anew from what is held now.</summary>
        public static void ResetPeak() { lock (_lock) _peak = 0; }

        /// <summary>
        /// Destroyed, and the browser may still hold the memory: WebKit does until it collects its garbage (<see cref="Backend.WebGPUBackend.CollectAfterDestroyedBytes"/>). Always 0 in other browsers, which give it back at once.
        /// </summary>
        public static long DestroyedBytes => WebGPUDispatchPlan.InWebKit ? WebGPUDispatchPlan.DestroyedBytes : 0;

        /// <summary>
        /// Record WHO allocated each buffer from now on: the first stack frame outside SpawnDev.ILGPU / ILGPU /
        /// System (see <see cref="TopCreationSites"/>). Costs a stack walk per allocation - diagnostics only.
        /// </summary>
        /// <remarks>
        /// Needs managed stack frames. A Blazor WebAssembly AOT build does not expose the frames of its compiled code,
        /// so sites there come out as "(unknown)"; use an interpreted (non-AOT) build to find who allocated.
        /// </remarks>
        public static bool CaptureCreationSites { get; set; }

        internal static void Track(string label, long bytes, bool staging)
        {
            string? site = CaptureCreationSites ? CreationSite() : null;
            lock (_lock)
            {
                _live[label] = bytes;
                if (site != null) _siteOf[label] = site;
                if (staging) _stagingBytes += bytes; else _storageBytes += bytes;
                _peak = Math.Max(_peak, _storageBytes + _stagingBytes + DestroyedBytes);
            }
        }

        internal static void Untrack(string label, long bytes, bool staging)
        {
            lock (_lock)
            {
                if (_live.Remove(label))
                {
                    _siteOf.Remove(label); WebGPUDispatchPlan.Destroyed(bytes);
                    if (staging) _stagingBytes -= bytes; else _storageBytes -= bytes;
                }
            }
        }

        /// <summary>
        /// The first <see cref="CreationSiteDepth"/> caller frames that are not the allocator machinery itself, innermost
        /// first, joined by " &lt; ". Async state-machine frames are reported by their source method name.
        /// </summary>
        [UnconditionalSuppressMessage("Trimming", "IL2026", Justification = global::ILGPU.Util.TrimmingAnnotations.DiagnosticStackFrame)]
        static string CreationSite()
        {
            var st = new System.Diagnostics.StackTrace(2, false);
            var sb = new System.Text.StringBuilder();
            int taken = 0;
            for (int i = 0; i < st.FrameCount && taken < CreationSiteDepth; i++)
            {
                var m = st.GetFrame(i)?.GetMethod();
                var t = m?.DeclaringType;
                if (t == null) continue;
                string ns = t.Namespace ?? "";
                if (ns.StartsWith("SpawnDev.ILGPU.WebGPU", StringComparison.Ordinal)
                    || ns.StartsWith("SpawnDev.ILGPU.Runtime", StringComparison.Ordinal)
                    || ns.StartsWith("ILGPU", StringComparison.Ordinal)
                    || ns.StartsWith("System", StringComparison.Ordinal))
                    continue;
                // Name chain, not FullName: a generic type's FullName embeds assembly-qualified type arguments
                // ("ContentParamBuffers`1[[System.Int32, System.Private.CoreLib, ...]]").
                string typeName = TypeDisplayName(t), methodName = m!.Name;
                // Compiler-generated names: "Owner+<Method>d__12" (async), "Owner+<>c+<<Method>b__3_0>d" (async lambda),
                // "Owner+<>c__DisplayClass5_0" with method "<Method>b__0" (lambda). Report Owner.Method.
                int lt = typeName.IndexOf("+<", StringComparison.Ordinal);
                if (lt > 0)
                {
                    string generated = FirstSourceName(typeName.Substring(lt)) ?? FirstSourceName(methodName);
                    if (generated != null) methodName = generated;
                    typeName = typeName.Substring(0, lt);
                }
                else if (FirstSourceName(methodName) is string lambdaOwner) methodName = lambdaOwner;
                if (taken > 0) sb.Append(" < ");
                sb.Append(typeName).Append('.').Append(methodName);
                taken++;
            }
            return taken == 0 ? "(unknown)" : sb.ToString();
        }

        /// <summary>"Outer+Inner" without namespace or generic arity ("ContentParamBuffers", not "...`1[[...]]").</summary>
        static string TypeDisplayName(Type t)
        {
            string name = t.Name;
            int tick = name.IndexOf('`');
            if (tick > 0) name = name.Substring(0, tick);
            return t.DeclaringType != null ? TypeDisplayName(t.DeclaringType) + "+" + name : name;
        }

        /// <summary>The first non-empty "&lt;Name&gt;" in a compiler-generated name, or null.</summary>
        static string? FirstSourceName(string s)
        {
            for (int i = 0; i < s.Length; i++)
            {
                if (s[i] != '<') continue;
                int end = i + 1;
                while (end < s.Length && s[end] != '<' && s[end] != '>') end++;
                if (end < s.Length && s[end] == '>' && end > i + 1) return s.Substring(i + 1, end - i - 1);
            }
            return null;
        }

        /// <summary>How many caller frames <see cref="CaptureCreationSites"/> records per buffer (default 3).</summary>
        public static int CreationSiteDepth { get; set; } = 3;

        /// <summary>
        /// Live buffers grouped by creation site (<see cref="CaptureCreationSites"/> must have been on when they were
        /// allocated), largest total first: (site, buffer count, bytes). Buffers allocated with capture off are "(not captured)".
        /// </summary>
        public static List<(string Site, int Count, long Bytes)> TopCreationSites(int count = 10)
        {
            var agg = new Dictionary<string, (int Count, long Bytes)>(StringComparer.Ordinal);
            lock (_lock)
                foreach (var kv in _live)
                {
                    string site = _siteOf.TryGetValue(kv.Key, out var s2) ? s2 : "(not captured)";
                    agg.TryGetValue(site, out var cur);
                    agg[site] = (cur.Count + 1, cur.Bytes + kv.Value);
                }
            var all = new List<(string Site, int Count, long Bytes)>();
            foreach (var kv in agg) all.Add((kv.Key, kv.Value.Count, kv.Value.Bytes));
            all.Sort((a, b) => b.Bytes != a.Bytes ? b.Bytes.CompareTo(a.Bytes) : b.Count.CompareTo(a.Count));
            if (all.Count > count) all.RemoveRange(count, all.Count - count);
            return all;
        }

        /// <summary>Bytes held by live, owned WebGPU storage buffers (all accelerators in this process).</summary>
        public static long LiveStorageBytes { get { lock (_lock) return _storageBytes; } }

        /// <summary>Bytes held by live cached readback staging buffers (one per buffer that was ever read back).</summary>
        public static long LiveStagingBytes { get { lock (_lock) return _stagingBytes; } }

        /// <summary>Number of live accounted buffers (storage + staging).</summary>
        public static int LiveBufferCount { get { lock (_lock) return _live.Count; } }

        /// <summary>The <paramref name="count"/> largest live accounted buffers, largest first: (label, bytes).</summary>
        public static List<(string Label, long Bytes)> LargestLiveBuffers(int count = 10)
        {
            // No LINQ: this is a diagnostics path that runs in Blazor WASM (see the ilgpu_transpiler skill).
            var all = new List<(string Label, long Bytes)>();
            lock (_lock)
                foreach (var kv in _live) all.Add((kv.Key, kv.Value));
            all.Sort((a, b) => b.Bytes.CompareTo(a.Bytes));
            if (all.Count > count) all.RemoveRange(count, all.Count - count);
            return all;
        }
    }
}
