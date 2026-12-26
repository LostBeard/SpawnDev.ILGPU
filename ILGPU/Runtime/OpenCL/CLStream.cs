// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2019-2021 ILGPU Project
//                                    www.ilgpu.net
//
// File: CLStream.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;
using System.Diagnostics.CodeAnalysis;
using static ILGPU.Runtime.OpenCL.CLAPI;

namespace ILGPU.Runtime.OpenCL
{
    /// <summary>
    /// Represents an OpenCL stream.
    /// </summary>
    [SuppressMessage(
        "Microsoft.Naming",
        "CA1711:IdentifiersShouldNotHaveIncorrectSuffix")]
    public sealed class CLStream : AcceleratorStream
    {
        #region Instance

        private IntPtr queuePtr;
        private readonly bool responsibleForHandle;

        internal CLStream(
            Accelerator accelerator,
            IntPtr ptr,
            bool responsible)
            : base(accelerator)
        {
            queuePtr = ptr;
            responsibleForHandle = responsible;
            NeedsBarriers = true;
        }

        internal CLStream(CLAccelerator accelerator)
            : base(accelerator)
        {
            CLCommandQueueProperties properties =
                Accelerator.Context.Properties.EnableProfiling
                ? CLCommandQueueProperties.CL_QUEUE_PROFILING_ENABLE
                : default;
            CLException.ThrowIfFailed(
                CurrentAPI.CreateCommandQueue(
                    accelerator.PlatformVersion,
                    accelerator.DeviceId,
                    accelerator.NativePtr,
                    properties,
                    out queuePtr));
            responsibleForHandle = true;
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the native OpenCL command queue.
        /// </summary>
        public IntPtr CommandQueue => queuePtr;

        /// <summary>
        /// Returns true if a command has to be kept from starting before the ones in
        /// front of it are done. The queues created here are in-order ones, which do that
        /// by themselves; one from outside may run its commands in any order.
        /// </summary>
        internal bool NeedsBarriers { get; }

        #endregion

        #region Methods

        /// <summary cref="AcceleratorStream.Synchronize"/>
        public override void Synchronize()
        {
            CLException.ThrowIfFailed(
                CurrentAPI.FinishCommandQueue(queuePtr));
            Accelerator.ReleaseFinalizedObjects();
        }

        /// <summary cref="AcceleratorStream.Flush"/>
        public override void Flush() =>
            CLException.ThrowIfFailed(CurrentAPI.FlushCommandQueue(queuePtr));

        /// <inheritdoc/>
        protected unsafe override ProfilingMarker AddProfilingMarkerInternal()
        {
            using var binding = Accelerator.BindScoped();

            IntPtr* profilingEvent = stackalloc IntPtr[1];
            // Not a barrier: NVIDIA's driver gives the event of a barrier no times, they are
            // all 0 (621.14). Test: ProfilingMarkers_TimeBetweenTwoMarks.
            CLException.ThrowIfFailed(
                CurrentAPI.EnqueueMarker(queuePtr, profilingEvent));

            // WORKAROUND: The OpenCL event needs to be awaited now, otherwise
            // it does not contain the correct timing - it appears to have the timing
            // of whenever it gets awaited.
            var marker = new CLProfilingMarker(Accelerator, *profilingEvent);
            marker.Synchronize();
            return marker;
        }

        #endregion

        #region IDisposable

        /// <summary>
        /// Disposes this OpenCL stream.
        /// </summary>
        protected override void DisposeAcceleratorObject(bool disposing)
        {
            if (!responsibleForHandle || queuePtr == IntPtr.Zero)
                return;

            // A released queue goes on with its commands, and the end of a page lock has to
            // come after the copies that use its memory
            if (disposing && Accelerator is CLAccelerator { HasPageLocks: true })
                CLException.ThrowIfFailed(CurrentAPI.FinishCommandQueue(queuePtr));

            CLException.VerifyDisposed(
                disposing,
                CurrentAPI.ReleaseCommandQueue(queuePtr));
            queuePtr = IntPtr.Zero;
        }

        #endregion
    }
}
