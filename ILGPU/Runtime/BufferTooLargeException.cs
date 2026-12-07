// ---------------------------------------------------------------------------------------
//                                   SpawnDev.ILGPU
//
// File: BufferTooLargeException.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;

namespace ILGPU.Runtime
{
    /// <summary>
    /// Thrown by <see cref="Accelerator.AllocateRaw(long, int, int)"/> (and every Allocate overload, which go through
    /// it) when one buffer would be larger than <see cref="Accelerator.MaxBufferLengthInBytes"/>, before anything is
    /// allocated. Split the data into several buffers (tile it) at most that many bytes each.
    /// </summary>
    /// <remarks>
    /// An <see cref="ArgumentOutOfRangeException"/>, as the size checks of the WebGL and Wasm buffers were before
    /// this type existed, so code that caught those keeps working.
    /// </remarks>
    [Serializable]
    public sealed class BufferTooLargeException : ArgumentOutOfRangeException
    {
        /// <summary>
        /// Creates the exception for a request of <paramref name="requestedBytes"/> on an accelerator whose largest
        /// buffer is <paramref name="maxBytes"/>.
        /// </summary>
        /// <param name="acceleratorType">The type of the accelerator.</param>
        /// <param name="acceleratorName">The name of the accelerator.</param>
        /// <param name="requestedBytes">The bytes the buffer would have needed.</param>
        /// <param name="maxBytes">The largest buffer the accelerator can allocate and bind, in bytes.</param>
        public BufferTooLargeException(
            AcceleratorType acceleratorType,
            string acceleratorName,
            long requestedBytes,
            long maxBytes)
            : base(
                  "length",
                  requestedBytes,
                  $"A buffer of {requestedBytes} bytes is larger than the largest buffer {acceleratorType} accelerator " +
                  $"'{acceleratorName}' can allocate and bind, {maxBytes} bytes (Accelerator.MaxBufferLengthInBytes). " +
                  "Split the data into buffers of at most that size.")
        {
            AcceleratorType = acceleratorType;
            RequestedBytes = requestedBytes;
            MaxBytes = maxBytes;
        }

        /// <summary>Creates the exception without sizes (the standard exception constructor).</summary>
        public BufferTooLargeException() { }

        /// <summary>Creates the exception with a message and no sizes (the standard exception constructor).</summary>
        /// <param name="message">The message.</param>
        public BufferTooLargeException(string message) : base(message) { }

        /// <summary>Creates the exception with a message, a cause and no sizes (the standard exception constructor).</summary>
        /// <param name="message">The message.</param>
        /// <param name="innerException">The cause.</param>
        public BufferTooLargeException(string message, Exception innerException) : base(message, innerException) { }

        /// <summary>The type of the accelerator that refused the buffer.</summary>
        public AcceleratorType AcceleratorType { get; }

        /// <summary>The bytes the buffer would have needed.</summary>
        public long RequestedBytes { get; }

        /// <summary>The largest buffer the accelerator can allocate and bind, in bytes.</summary>
        public long MaxBytes { get; }
    }
}
