// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: CLPageLockScope.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;
using System.Collections.Generic;
using static ILGPU.Runtime.OpenCL.CLAPI;

namespace ILGPU.Runtime.OpenCL
{
    /// <summary>
    /// Represents an OpenCL page lock scope.
    /// </summary>
    public sealed class CLPageLockScope<T> : PageLockScope<T>
        where T : unmanaged
    {
        private readonly CLPageLock pageLock;

        /// <summary>
        /// Constructs a page lock scope for the accelerator.
        /// </summary>
        /// <param name="accelerator">The associated accelerator.</param>
        /// <param name="pageLock">The page lock.</param>
        /// <param name="numElements">The number of elements in the buffer.</param>
        internal CLPageLockScope(
            CLAccelerator accelerator,
            CLPageLock pageLock,
            long numElements)
            : base(accelerator, pageLock.HostPtr, numElements)
        {
            this.pageLock = pageLock;
        }

        /// <inheritdoc/>
        protected override void DisposeAcceleratorObject(bool disposing)
        {
            // A copy returns before it is done, and the device goes on using the memory
            if (disposing)
                Accelerator.Synchronize();
            pageLock.Release(disposing);
            base.DisposeAcceleratorObject(disposing);
        }
    }

    /// <summary>
    /// Host memory the driver has locked: a buffer over it (CL_MEM_USE_HOST_PTR) that stays
    /// mapped. A copy from or to it goes straight to the device and returns at once, where
    /// one with ordinary memory passes through the driver's own (RTX 4070: 26 GB/s against
    /// 9 to 11). Kernels never see the buffer.
    /// </summary>
    internal sealed class CLPageLock
    {
        /// <summary>
        /// The memory that is locked now, in all contexts. OpenCL leaves undefined what
        /// happens to two buffers over the same host memory.
        /// </summary>
        private static readonly List<(ulong Start, ulong End)> Locked =
            new List<(ulong, ulong)>();

        private readonly CLAccelerator accelerator;
        private readonly IntPtr buffer;
        private readonly (ulong Start, ulong End) range;

        private CLPageLock(
            CLAccelerator accelerator,
            IntPtr hostPtr,
            IntPtr buffer,
            (ulong, ulong) range)
        {
            this.accelerator = accelerator;
            this.buffer = buffer;
            this.range = range;
            HostPtr = hostPtr;
        }

        /// <summary>
        /// Returns the address of the locked memory.
        /// </summary>
        public IntPtr HostPtr { get; }

        /// <summary>
        /// Locks the given memory. Returns null if that is not possible: it is too large for
        /// one buffer, (partly) locked already, or the driver cannot lock more. Copies work
        /// without a lock, too.
        /// </summary>
        /// <param name="accelerator">The associated accelerator.</param>
        /// <param name="hostPtr">The (pinned) memory to lock.</param>
        /// <param name="lengthInBytes">The length in bytes.</param>
        /// <returns>The page lock, or null.</returns>
        public static CLPageLock? TryCreate(
            CLAccelerator accelerator,
            IntPtr hostPtr,
            long lengthInBytes)
        {
            if (lengthInBytes < 1 ||
                lengthInBytes > accelerator.Device.MaxBufferLengthInBytes)
            {
                return null;
            }

            ulong start = (ulong)hostPtr.ToInt64();
            var range = (Start: start, End: start + (ulong)lengthInBytes);
            lock (Locked)
            {
                foreach (var (otherStart, otherEnd) in Locked)
                {
                    if (range.Start < otherEnd && otherStart < range.End)
                        return null;
                }
                Locked.Add(range);
            }

            var size = new IntPtr(lengthInBytes);
            var buffer = IntPtr.Zero;
            bool isLocked = false;
            try
            {
                if (CurrentAPI.CreateBuffer(
                    accelerator.NativePtr,
                    CLBufferFlags.CL_MEM_READ_WRITE | CLBufferFlags.CL_MEM_USE_HOST_PTR,
                    size,
                    hostPtr,
                    out buffer) != CLError.CL_SUCCESS)
                {
                    buffer = IntPtr.Zero;
                    return null;
                }

                // Reading keeps the contents of the memory
                isLocked = CurrentAPI.MapBuffer(
                    accelerator.GetPageLockQueue(),
                    buffer,
                    CLMapFlags.CL_MAP_READ | CLMapFlags.CL_MAP_WRITE,
                    size,
                    out IntPtr mapped) == CLError.CL_SUCCESS && mapped == hostPtr;
                if (!isLocked)
                    return null;
                accelerator.AddPageLocks(1);
                return new CLPageLock(accelerator, hostPtr, buffer, range);
            }
            finally
            {
                if (!isLocked)
                {
                    if (buffer != IntPtr.Zero)
                        CurrentAPI.ReleaseBuffer(buffer);
                    Forget(range);
                }
            }
        }

        /// <summary>
        /// Ends the lock. The device must be done with the memory.
        /// </summary>
        /// <param name="disposing">
        /// True, if the method is not called by the finalizer.
        /// </param>
        public void Release(bool disposing)
        {
            var status = CurrentAPI.UnmapBuffer(
                accelerator.GetPageLockQueue(),
                buffer,
                HostPtr);
            var releaseStatus = CurrentAPI.ReleaseBuffer(buffer);
            accelerator.AddPageLocks(-1);
            Forget(range);
            CLException.VerifyDisposed(disposing, status);
            CLException.VerifyDisposed(disposing, releaseStatus);
        }

        private static void Forget((ulong, ulong) range)
        {
            lock (Locked)
                Locked.Remove(range);
        }
    }
}
