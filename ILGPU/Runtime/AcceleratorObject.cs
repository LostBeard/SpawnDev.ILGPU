// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                        Copyright (c) 2017-2023 ILGPU Project
//                                    www.ilgpu.net
//
// File: AcceleratorObject.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Util;
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Threading;

namespace ILGPU.Runtime
{
    /// <summary>
    /// Represents an abstract accelerator object.
    /// </summary>
    public interface IAcceleratorObject : IDisposable
    {
        /// <summary>
        /// Returns the associated accelerator.
        /// </summary>
        Accelerator Accelerator { get; }

        /// <summary>
        /// Returns the accelerator type of this object.
        /// </summary>
        AcceleratorType AcceleratorType { get; }
    }

    /// <summary>
    /// Represents the base class for all accelerator-dependent objects.
    /// </summary>
    /// <remarks>
    /// Note that accelerator objects are destroyed when their parent accelerator
    /// object is destroyed.
    /// </remarks>
    public abstract class AcceleratorObject : DisposeBase, IAcceleratorObject
    {
        #region Instance

        /// <summary>
        /// Constructs an accelerator object.
        /// </summary>
        /// <param name="accelerator">The associated accelerator.</param>
        protected AcceleratorObject(Accelerator accelerator)
        {
            Accelerator = accelerator;
            accelerator?.RegisterChildObject(this);
        }

        #endregion

        #region Properties

        /// <summary>
        /// Returns the associated accelerator.
        /// </summary>
        public Accelerator Accelerator { get; }

        /// <summary>
        /// Returns the accelerator type of this object.
        /// </summary>
        public AcceleratorType AcceleratorType =>
            Accelerator?.AcceleratorType ?? AcceleratorType.CPU;

        #endregion

        #region IDisposable

        /// <summary cref="DisposeBase.Dispose(bool)"/>
        protected sealed override void Dispose(bool disposing)
        {
            base.Dispose(disposing);

            // Leave the dispose functionality to the associated accelerator object
            if (Accelerator == null)
                DisposeAcceleratorObject_Accelerator(disposing);
            else if (disposing ? Accelerator.CannotReleaseNow(this) : Accelerator.ReleasesFinalizedObjectsLater)
                Accelerator.AddFinalizedObject(this);
            else
                Accelerator.DisposeChildObject_AcceleratorObject(this, disposing);
        }

        /// <summary>
        /// Marks an object as disposed that its finalizer leaves to
        /// <see cref="Accelerator.ReleaseFinalizedObjects"/>. False: it has been disposed before.
        /// </summary>
        internal bool MarkFinalized()
        {
            if (!MarkDisposed_Unsafe())
                return false;
            OnFinalized();
            return true;
        }

        /// <summary>
        /// Called by the finalizer of an object whose release comes later: for what cannot wait, without the driver.
        /// </summary>
        internal virtual void OnFinalized() { }

        /// <summary>
        /// True for buffers and page locks: they are released before new memory is allocated or locked, not only after the
        /// next synchronization. (A page lock's host memory may be gone already, and the next one can have its address.)
        /// </summary>
        internal virtual bool HoldsMemory => false;

        /// <summary>
        /// Releases the native part of an object after <see cref="MarkFinalized"/>.
        /// </summary>
        internal void ReleaseFinalized()
        {
            if (this is MemoryBuffer buffer)
                buffer.UntrackDeviceBytes();
            // nobody can do anything about an error here, least of all the thread that only wanted to synchronize
            try { DisposeAcceleratorObject(false); }
            catch (AcceleratorException) { }
        }

        /// <summary>
        /// Disposes this accelerator object. Implementations of this function can
        /// assume that the associated accelerator is currently bound and active.
        /// </summary>
        /// <param name="disposing">
        /// True, if the method is not called by the finalizer.
        /// </param>
        /// <remarks>
        /// This function is called by the owning accelerator instance. This can either
        /// be <see cref="Accelerator.DisposeChildObject_AcceleratorObject(
        /// AcceleratorObject, bool)"/> or
        /// <see cref="Accelerator.DisposeChildObjects_SyncRoot(bool)"/>.
        /// </remarks>
        internal void DisposeAcceleratorObject_Accelerator(bool disposing)
        {
            if (!MarkDisposed_Unsafe())
                return;
            if (this is MemoryBuffer buffer)
                buffer.UntrackDeviceBytes();
            DisposeAcceleratorObject(disposing);
        }

        /// <summary>
        /// Disposes this accelerator object. Implementations of this function can
        /// assume that the associated accelerator is currently bound and active.
        /// </summary>
        /// <param name="disposing">
        /// True, if the method is not called by the finalizer.
        /// </param>
        /// <remarks>
        /// This function is called by the owning accelerator instance. This can either
        /// be <see cref="Accelerator.DisposeChildObject_AcceleratorObject(
        /// AcceleratorObject, bool)"/> or
        /// <see cref="Accelerator.DisposeChildObjects_SyncRoot(bool)"/>.
        /// </remarks>
        protected abstract void DisposeAcceleratorObject(bool disposing);

        #endregion
    }

    partial class Accelerator
    {
        #region Constants

        /// <summary>
        /// Constant to control GC invocations.
        /// </summary>
        private const int NumberNewChildObjectsUntilGC = 4096;

        /// <summary>
        /// Minimum number of child objects before we apply GC.
        /// </summary>
        /// <remarks>
        /// Should be less or equal to <see cref="NumberNewChildObjectsUntilGC"/>.
        /// </remarks>
        private const int MinNumberOfChildObjectsInGC = 1024;

        #endregion

        #region Instance

        /// <summary>
        /// The list of linked child objects.
        /// </summary>
        [DebuggerBrowsable(DebuggerBrowsableState.Never)]
        private List<WeakReference<AcceleratorObject>> childObjects =
            new List<WeakReference<AcceleratorObject>>(MinNumberOfChildObjectsInGC);

        #endregion

        #region Properties

        /// <summary>
        /// Returns the number of the registered child objects that depend on this
        /// accelerator object.
        /// </summary>
        /// <remarks>
        /// Objects that are gone already are counted, too, until the list is cleaned up,
        /// which happens every few thousand registrations. See
        /// <see cref="GetLiveChildObjects"/>.
        /// </remarks>
        public int NumberChildObjects
        {
            get
            {
                lock (syncRoot)
                    return childObjects.Count;
            }
        }

        /// <summary>
        /// True, if a GC run is requested to clean disposed child objects.
        /// </summary>
        /// <remarks>This method is invoked in the scope of the locked
        /// <see cref="syncRoot"/> object.</remarks>
        private bool RequestChildObjectsGC_SyncRoot =>
            (childObjects.Count + 1) % NumberNewChildObjectsUntilGC == 0;

        #endregion

        #region Methods

        /// <summary>
        /// Returns the child objects (buffers, streams, kernels) that still exist: those
        /// in use, and those that the garbage collector has not removed yet, disposed or
        /// not.
        /// </summary>
        /// <remarks>
        /// For finding out what a program keeps, or keeps creating. The result holds the
        /// objects: none of them is collected as long as somebody has it.
        /// </remarks>
        public AcceleratorObject[] GetLiveChildObjects()
        {
            lock (syncRoot)
            {
                var result = new List<AcceleratorObject>(childObjects.Count);
                foreach (var child in childObjects)
                {
                    if (child.TryGetTarget(out var acceleratorObject))
                        result.Add(acceleratorObject);
                }
                return result.ToArray();
            }
        }

        /// <summary>
        /// Registers a child object with the current accelerator object.
        /// </summary>
        /// <param name="child">The child object to register.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal void RegisterChildObject<T>(T child)
            where T : AcceleratorObject
        {
            var objRef = new WeakReference<AcceleratorObject>(child);
            if (AcceleratorObjectWatch.AnyOpen)
                AcceleratorObjectWatch.Add(this, objRef);
            lock (syncRoot)
            {
                childObjects.Add(objRef);
                RequestGC_SyncRoot();
            }
        }

        /// <summary>
        /// Perform an action on each child object.
        /// </summary>
        /// <typeparam name="T">The type of child object.</typeparam>
        /// <param name="callback">The action to perform on the object.</param>
        protected void ForEachChildObject<T>(Action<T> callback)
            where T : AcceleratorObject
        {
            lock (syncRoot)
            {
                foreach (var child in childObjects)
                {
                    if (child.TryGetTarget(out var acceleratorObject) &&
                        acceleratorObject is T t)
                    {
                        callback(t);
                    }
                }
            }
        }

        #endregion

        #region Finalized Objects

        // The finalizer thread is the wrong place to release something of a driver. The call can wait for work of the
        // device, and with it wait the finalizers of the whole program and, as it held the lock of the accelerator, every
        // thread that allocates or loads anything. cuModuleUnload never came back there (GeForce 940MX, driver 430.63,
        // 2026-12-24, found by Worf), and nothing went on. A cuMemFree at a random moment also destroys the graph that a
        // stream is recording. So the finalizer only puts the object into a queue, and a thread that uses the accelerator
        // releases it, without the lock: buffers and page locks before the next one, everything else
        // after a synchronization when no stream has work left.

        /// <summary>
        /// Finalized buffers and page locks, and other finalized objects, whose native parts are still there.
        /// </summary>
        [DebuggerBrowsable(DebuggerBrowsableState.Never)]
        private readonly ConcurrentQueue<AcceleratorObject> finalizedMemory = new(), finalizedObjects = new();

        /// <summary>
        /// True if finalizers leave the release to the threads that use the accelerator: where it calls into a driver.
        /// </summary>
        internal virtual bool ReleasesFinalizedObjectsLater => false;

        /// <summary>
        /// True if the calling thread must not call into the driver to release something now. What it disposes is treated
        /// like something its finalizer left behind: released by the next one who can.
        /// </summary>
        internal virtual bool CannotReleaseNow(AcceleratorObject? acceleratorObject) => false;

        /// <summary>
        /// The number of objects (buffers, kernels, streams, ...) that were collected without having been disposed and
        /// whose native parts have not been released yet (SpawnDev 5.4.97, a diagnostic). On CUDA and OpenCL that happens
        /// at the next allocation or page lock (buffers, page locks) or at a synchronization after which
        /// no stream has work left (everything); on the other accelerators at once.
        /// </summary>
        public int NumberFinalizedObjects => finalizedMemory.Count + finalizedObjects.Count;

        /// <summary>
        /// Takes an object from its finalizer.
        /// </summary>
        internal void AddFinalizedObject(AcceleratorObject acceleratorObject)
        {
            // the native part goes with the accelerator
            if (IsDisposed || !acceleratorObject.MarkFinalized())
                return;
            (acceleratorObject.HoldsMemory ? finalizedMemory : finalizedObjects).Enqueue(acceleratorObject);
        }

        /// <summary>
        /// Releases finalized buffers and page locks. Called before an allocation or a page lock.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal void ReleaseFinalizedMemory()
        {
            if (!finalizedMemory.IsEmpty)
                ReleaseFinalized(finalizedMemory);
        }

        /// <summary>
        /// Releases everything that was finalized, unless a stream is still busy. Called after a synchronization.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal void ReleaseFinalizedObjects()
        {
            ReleaseFinalizedMemory();
            if (!finalizedObjects.IsEmpty)
                ReleaseFinalized(finalizedObjects);
        }

        private void ReleaseFinalized(ConcurrentQueue<AcceleratorObject> objects)
        {
            // Not while a stream records a graph (see ActiveStreamCaptures). One thread at a time, the others go on.
            // (nor on a thread that records one on another accelerator)
            if (IsDisposed || CannotReleaseNow(null) || !TryBeginCallForAllStreams())
                return;
            if (!Monitor.TryEnter(objects))
            {
                EndCallForAllStreams();
                return;
            }
            try
            {
                using var binding = BindScoped();
                // A kernel is often collected right after its launch, which may still wait in a stream. Nobody can launch
                // it any more, so once every stream has been seen idle after that it is not in use. What is finalized
                // from here on waits for the next time.
                int count = objects.Count;
                if (objects == finalizedObjects && AnyStreamIsBusy())
                    return;
                for (; count > 0 && objects.TryDequeue(out var acceleratorObject); --count)
                    acceleratorObject.ReleaseFinalized();
            }
            finally
            {
                Monitor.Exit(objects);
                EndCallForAllStreams();
            }
        }

        /// <summary>
        /// Passes on the finalized objects that are not released yet, except buffers and page locks.
        /// </summary>
        internal void ForEachFinalizedObject(Action<AcceleratorObject> callback)
        {
            foreach (var finalized in finalizedObjects)
                callback(finalized);
        }

        /// <summary>
        /// True if the stream has work that is not done, where the driver does not itself keep a kernel until its
        /// launches are done.
        /// </summary>
        internal virtual bool IsBusy(AcceleratorStream stream) => false;

        /// <summary>
        /// True if a stream is busy, a finalized one, too, or if the streams cannot be asked now.
        /// </summary>
        private bool AnyStreamIsBusy()
        {
            // (another thread can hold the lock for as long as it compiles a kernel)
            if (!Monitor.TryEnter(syncRoot))
                return true;
            try
            {
                foreach (var child in childObjects)
                {
                    if (child.TryGetTarget(out var target) && target is AcceleratorStream stream && IsBusy(stream))
                        return true;
                }
            }
            finally
            {
                Monitor.Exit(syncRoot);
            }
            foreach (var finalized in finalizedObjects)
            {
                if (finalized is AcceleratorStream stream && IsBusy(stream))
                    return true;
            }
            return false;
        }

        #endregion

        #region Dispose Functionality

        /// <summary>
        /// Disposes the given child object associated with this accelerator instance.
        /// CAUTION: this function is invoked by the
        /// <see cref="AcceleratorObject.Dispose(bool)"/> function only. It should
        /// never be called in a different context.
        /// </summary>
        /// <param name="acceleratorObject">The object to dispose.</param>
        /// <param name="disposing">
        /// True, if the method is not called by the finalizer.
        /// </param>
        internal void DisposeChildObject_AcceleratorObject(
            AcceleratorObject acceleratorObject,
            bool disposing)
        {
            // Assert that this object belongs to us.
            Debug.Assert(
                acceleratorObject.Accelerator == this,
                "Invalid accelerator association");

            // Lock the current accelerator syncLock to avoid ongoing disposes
            lock (syncRoot)
            {
                // Check the native pointer of the current accelerator
                if (IsDisposed)
                    return;

                // Ensure that we have a valid accelerator binding
                var binding = BindScoped();

                // Dispose the actual accelerator object
                acceleratorObject.DisposeAcceleratorObject_Accelerator(disposing);

                // Recover the current binding
                binding.Recover();
            }
        }

        /// <summary>
        /// Disposes all child objects that are still alive since they are not allowed
        /// to live longer than the parent accelerator object.
        /// </summary>
        private void DisposeChildObjects_SyncRoot(bool disposing)
        {
            while (finalizedMemory.TryDequeue(out var finalized) || finalizedObjects.TryDequeue(out finalized))
                finalized.ReleaseFinalized();
            foreach (var childObject in childObjects)
            {
                // Try to get the actual child object and dispose it
                if (childObject.TryGetTarget(out AcceleratorObject? obj))
                {
                    // We can safely dispose the object at this point since the current
                    // accelerator is bound and the syncRoot lock is acquired
                    obj.DisposeAcceleratorObject_Accelerator(disposing);
                }
            }
            childObjects.Clear();
        }

        /// <summary>
        /// GC method to clean disposed child objects.
        /// </summary>
        /// <remarks>This method is invoked in the scope of the locked
        /// <see cref="syncRoot"/> object.</remarks>
        private void ChildObjectsGC_SyncRoot()
        {
            if (childObjects.Count < MinNumberOfChildObjectsInGC)
                return;

            var oldObjects = childObjects;
            childObjects = new List<WeakReference<AcceleratorObject>>();
            foreach (var childObject in oldObjects)
            {
                if (childObject.TryGetTarget(out AcceleratorObject? _))
                    childObjects.Add(childObject);
            }
        }

        #endregion
    }
}
