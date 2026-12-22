// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2019-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: CLMemoryBuffer.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Resources;
using ILGPU.Util;
using System;
using static ILGPU.Runtime.OpenCL.CLAPI;

namespace ILGPU.Runtime.OpenCL
{
    /// <summary>
    /// Represents an unmanaged OpenCL buffer.
    /// </summary>
    public sealed class CLMemoryBuffer : MemoryBuffer
    {
        #region Static

        /// <summary>
        /// Performs an OpenCL memset operation.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="stream">The CL stream to use (must not be null)</param>
        /// <param name="value">The value to write into the buffer.</param>
        /// <param name="targetView">The target view to write to.</param>
        public static void CLMemSet<T>(
            CLStream stream,
            byte value,
            in ArrayView<T> targetView)
            where T : unmanaged
        {
            if (stream is null)
                throw new ArgumentNullException(nameof(stream));

            if (targetView.GetAcceleratorType() != AcceleratorType.OpenCL)
            {
                throw new NotSupportedException(
                    RuntimeErrorMessages.NotSupportedTargetAccelerator);
            }

            var binding = stream.Accelerator.BindScoped();

            var target = targetView.Buffer;
            CLException.ThrowIfFailed(
                CurrentAPI.FillBuffer(
                    stream,
                    target.NativePtr,
                    value,
                    // The VIEW's own byte offset. targetView is typically the raw ArrayView<byte> built by
                    // MemoryBuffer.MemSet, whose Index is already in bytes; multiplying by the BUFFER's element
                    // size (4 for an int buffer) filled 4x too far in - a sub-view MemSetToZero cleared the
                    // wrong range and left its own untouched (DispatchBatching_OrderedChain_MatchesReference).
                    new IntPtr(targetView.GetIndexInBytes()),
                    new IntPtr(targetView.LengthInBytes)));

            binding.Recover();
        }

        /// <summary>
        /// Performs an OpenCL copy operation.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="stream">The CL stream to use (must not be null)</param>
        /// <param name="sourceView">The source view to copy from.</param>
        /// <param name="targetView">The target view to copy to.</param>
        public static void CLCopy<T>(
            CLStream stream,
            in ArrayView<T> sourceView,
            in ArrayView<T> targetView)
            where T : unmanaged
        {
            if (stream is null)
                throw new ArgumentNullException(nameof(stream));

            using var binding = stream.Accelerator.BindScoped();

            var sourceType = sourceView.GetAcceleratorType();
            var targetType = targetView.GetAcceleratorType();

            var source = sourceView.Buffer;
            var target = targetView.Buffer;

            // Velocity buffers are host memory like the CPU ones
            if ((sourceType == AcceleratorType.CPU ||
                 sourceType == AcceleratorType.Velocity) &&
                targetType == AcceleratorType.OpenCL)
            {
                // Copy from CPU to GPU
                CLException.ThrowIfFailed(
                    CurrentAPI.WriteBuffer(
                        stream,
                        target.NativePtr,
                        false,
                        // Offsets and extent come from the VIEWS, in bytes: `Index * ElementSize` put a packed
                        // 4-bit view (ElementSize 1, two elements per byte) twice too far, and the source BUFFER's
                        // length copied all of it when the source view was a part of a larger host buffer.
                        new IntPtr(targetView.GetIndexInBytes()),
                        new IntPtr(sourceView.LengthInBytes),
                        sourceView.LoadEffectiveAddressAsPtr()));
                return;
            }
            else if (sourceType == AcceleratorType.OpenCL)
            {
                switch (targetType)
                {
                    case AcceleratorType.CPU:
                    case AcceleratorType.Velocity:
                        // Copy from GPU to CPU
                        CLException.ThrowIfFailed(
                            CurrentAPI.ReadBuffer(
                                stream,
                                source.NativePtr,
                                false,
                                new IntPtr(sourceView.GetIndexInBytes()),
                                new IntPtr(targetView.LengthInBytes),
                                targetView.LoadEffectiveAddressAsPtr()));
                        return;
                    case AcceleratorType.OpenCL:
                        // Copy from GPU to GPU
                        if (source.NativePtr == target.NativePtr &&
                            RangesOverlap(
                                sourceView.GetIndexInBytes(),
                                targetView.GetIndexInBytes(),
                                targetView.LengthInBytes))
                        {
                            CLCopyOverlapping(
                                stream,
                                source.NativePtr,
                                sourceView.GetIndexInBytes(),
                                targetView.GetIndexInBytes(),
                                targetView.LengthInBytes);
                            return;
                        }
                        CLException.ThrowIfFailed(
                            CurrentAPI.CopyBuffer(
                                stream,
                                source.NativePtr,
                                target.NativePtr,
                                new IntPtr(sourceView.GetIndexInBytes()),
                                new IntPtr(targetView.GetIndexInBytes()),
                                new IntPtr(targetView.LengthInBytes)));
                        return;
                }
            }
            throw new NotSupportedException(
                RuntimeErrorMessages.NotSupportedTargetAccelerator);
        }

        /// <summary>
        /// Returns true if two ranges of the given length (in bytes) overlap.
        /// </summary>
        private static bool RangesOverlap(long first, long second, long length) =>
            Math.Abs(first - second) < length;

        /// <summary>
        /// Copies between two overlapping ranges of one buffer like memmove, through a
        /// scratch buffer: OpenCL refuses such a copy (CL_MEM_COPY_OVERLAP).
        /// </summary>
        private static void CLCopyOverlapping(
            CLStream stream,
            IntPtr buffer,
            long sourceOffset,
            long targetOffset,
            long lengthInBytes)
        {
            if (sourceOffset == targetOffset)
                return;

            var length = new IntPtr(lengthInBytes);
            CLException.ThrowIfFailed(
                CurrentAPI.CreateBuffer(
                    stream.Accelerator.NativePtr,
                    CLBufferFlags.CL_MEM_READ_WRITE,
                    length,
                    IntPtr.Zero,
                    out IntPtr scratch));
            try
            {
                CLException.ThrowIfFailed(
                    CurrentAPI.CopyBuffer(
                        stream,
                        buffer,
                        scratch,
                        new IntPtr(sourceOffset),
                        IntPtr.Zero,
                        length));
                CLException.ThrowIfFailed(
                    CurrentAPI.CopyBuffer(
                        stream,
                        scratch,
                        buffer,
                        IntPtr.Zero,
                        new IntPtr(targetOffset),
                        length));
            }
            finally
            {
                // OpenCL deletes the buffer once the queued commands that use it are done
                CLException.ThrowIfFailed(CurrentAPI.ReleaseBuffer(scratch));
            }
        }

        #endregion

        #region Instance

        /// <summary>
        /// Constructs a new CL buffer.
        /// </summary>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="length">The length of this buffer.</param>
        /// <param name="elementSize">The element size.</param>
        public CLMemoryBuffer(
            CLAccelerator accelerator,
            long length,
            int elementSize,
            int bitsPerElement = 0)
            : base(accelerator, length, elementSize, bitsPerElement)
        {
            if (LengthInBytes == 0)
            {
                NativePtr = IntPtr.Zero;
            }
            else
            {
                CLException.ThrowIfFailed(
                    CurrentAPI.CreateBuffer(
                        accelerator.NativePtr,
                        CLBufferFlags.CL_MEM_READ_WRITE,
                        new IntPtr(LengthInBytes),
                        IntPtr.Zero,
                        out IntPtr resultPtr));
                NativePtr = resultPtr;
            }
        }

        #endregion

        #region Methods

        /// <inheritdoc/>
        protected internal override void MemSet(
            AcceleratorStream stream,
            byte value,
            in ArrayView<byte> targetView) =>
            CLMemSet(stream.AsNotNullCast<CLStream>(), value, targetView);

        /// <inheritdoc/>
        protected internal override void CopyFrom(
            AcceleratorStream stream,
            in ArrayView<byte> sourceView,
            in ArrayView<byte> targetView) =>
            CLCopy(stream.AsNotNullCast<CLStream>(), sourceView, targetView);

        /// <inheritdoc/>
        protected internal override void CopyTo(
            AcceleratorStream stream,
            in ArrayView<byte> sourceView,
            in ArrayView<byte> targetView) =>
            CLCopy(stream.AsNotNullCast<CLStream>(), sourceView, targetView);

        #endregion

        #region IDisposable

        /// <summary>
        /// Disposes this OpenCL buffer.
        /// </summary>
        protected override void DisposeAcceleratorObject(bool disposing)
        {
            // Skip buffers with Length = 0
            if (NativePtr == IntPtr.Zero)
                return;

            CLException.VerifyDisposed(
                disposing,
                CurrentAPI.ReleaseBuffer(NativePtr));
            NativePtr = IntPtr.Zero;
        }

        #endregion
    }
}
