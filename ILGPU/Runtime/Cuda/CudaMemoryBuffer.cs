// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2017-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: CudaMemoryBuffer.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Resources;
using System;
using static ILGPU.Runtime.Cuda.CudaAPI;

namespace ILGPU.Runtime.Cuda
{
    /// <summary>
    /// Represents an unmanaged Cuda buffer.
    /// </summary>
    public sealed class CudaMemoryBuffer : MemoryBuffer
    {
        #region Static

        /// <summary>
        /// Performs a Cuda memset operation.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="stream">
        /// The Cuda stream to use (can be null to preserve backwards compatibility).
        /// </param>
        /// <param name="value">The value to write into the buffer.</param>
        /// <param name="targetView">The target view to write to.</param>
        public static void CudaMemSet<T>(
            CudaStream? stream,
            byte value,
            in ArrayView<T> targetView)
            where T : unmanaged
        {
            if (targetView.GetAcceleratorType() != AcceleratorType.Cuda)
            {
                throw new NotSupportedException(
                    RuntimeErrorMessages.NotSupportedTargetAccelerator);
            }

            using var binding = stream?.Accelerator.BindScoped();
            var targetAddress = targetView.LoadEffectiveAddressAsPtr();
            CudaException.ThrowIfFailed(
                CurrentAPI.Memset(
                    targetAddress,
                    value,
                    new IntPtr(targetView.LengthInBytes),
                    stream));
            stream?.RecordFill(targetAddress.ToInt64(), targetView.LengthInBytes);
        }

        /// <summary>
        /// Performs a Cuda copy operation.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="stream">
        /// The Cuda stream to use (can be null to preserve backwards compatibility).
        /// </param>
        /// <param name="sourceView">The source view to copy from.</param>
        /// <param name="targetView">The target view to copy to.</param>
        public static void CudaCopy<T>(
            CudaStream? stream,
            in ArrayView<T> sourceView,
            in ArrayView<T> targetView)
            where T : unmanaged
        {
            var sourceType = sourceView.GetAcceleratorType();
            var targetType = targetView.GetAcceleratorType();

            if (sourceType == AcceleratorType.OpenCL ||
                targetType == AcceleratorType.OpenCL)
            {
                throw new NotSupportedException(
                    RuntimeErrorMessages.NotSupportedTargetAccelerator);
            }

            var sourceAddress = sourceView.LoadEffectiveAddressAsPtr();
            var targetAddress = targetView.LoadEffectiveAddressAsPtr();
            var length = new IntPtr(targetView.LengthInBytes);

            // a) Copy from CPU to GPU
            // b) Copy from GPU to CPU
            // c) Copy from GPU to GPU
            using var binding = stream?.Accelerator.BindScoped();
            if (sourceType == AcceleratorType.Cuda &&
                targetType == AcceleratorType.Cuda &&
                Math.Abs(sourceAddress.ToInt64() - targetAddress.ToInt64()) <
                    targetView.LengthInBytes)
            {
                // The default stream is the NULL stream a null stream stands for
                (stream ?? (CudaStream)sourceView.Buffer.Accelerator.DefaultStream)
                    .CopyOverlapping(
                        sourceAddress.ToInt64(),
                        targetAddress.ToInt64(),
                        targetView.LengthInBytes);
                return;
            }
            CudaException.ThrowIfFailed(
                CurrentAPI.MemcpyAsync(
                    targetAddress,
                    sourceAddress,
                    length,
                    stream));
            stream?.RecordCopy(
                targetAddress.ToInt64(),
                sourceAddress.ToInt64(),
                length.ToInt64());
        }

        #endregion

        #region Instance

        /// <summary>
        /// Constructs a new Cuda buffer.
        /// </summary>
        /// <param name="accelerator">The accelerator.</param>
        /// <param name="length">The length of this buffer.</param>
        /// <param name="elementSize">The element size.</param>
        public CudaMemoryBuffer(
            CudaAccelerator accelerator,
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
                CudaException.ThrowIfFailed(
                    CurrentAPI.AllocateMemory(
                        out IntPtr resultPtr,
                        new IntPtr(LengthInBytes)));
                NativePtr = resultPtr;
            }
        }

        #endregion

        #region Methods

        /// <inheritdoc/>
        protected internal override unsafe void MemSet(
            AcceleratorStream stream,
            byte value,
            in ArrayView<byte> targetView) =>
            CudaMemSet(stream as CudaStream, value, targetView);

        /// <inheritdoc/>
        protected internal override void CopyFrom(
            AcceleratorStream stream,
            in ArrayView<byte> sourceView,
            in ArrayView<byte> targetView) =>
            CudaCopy(stream as CudaStream, sourceView, targetView);

        /// <inheritdoc/>
        protected internal override unsafe void CopyTo(
            AcceleratorStream stream,
            in ArrayView<byte> sourceView,
            in ArrayView<byte> targetView) =>
            CudaCopy(stream as CudaStream, sourceView, targetView);

        #endregion

        #region IDisposable

        /// <summary>
        /// Disposes this Cuda buffer.
        /// </summary>
        protected override void DisposeAcceleratorObject(bool disposing)
        {
            if (NativePtr != IntPtr.Zero)
            {
                try
                {
                    CudaException.VerifyDisposed(
                        disposing,
                        CurrentAPI.FreeMemory(NativePtr));
                }
                catch (CudaException)
                {
                    // Swallow CUDA errors during dispose to prevent one bad buffer
                    // from cascading and blocking disposal of remaining buffers.
                    // Common with large models (300+ buffers) where a prior kernel
                    // OOB write corrupts GPU memory state.
                }
                NativePtr = IntPtr.Zero;
            }
        }

        #endregion
    }
}
