// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 SpawnDev
//
// File: AcceleratorObjectWatch.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using System;
using System.Collections.Generic;
using System.Threading;

namespace ILGPU.Runtime
{
    /// <summary>
    /// Tells which buffers, streams, kernels and other objects of an accelerator one flow
    /// creates: the thread that opened the watch, what it awaits, and what is started from
    /// there. Other users of the accelerator are not counted, as they are in
    /// <see cref="Accelerator.GetLiveChildObjects"/>.
    /// </summary>
    /// <remarks>
    /// For finding out whether a step that is repeated still creates something, while others
    /// work on the same accelerator. Open and dispose it in the same method: an async method
    /// that opens it and returns takes it along. See
    /// <see cref="Accelerator.WatchNewObjects"/>.
    /// </remarks>
    public sealed class AcceleratorObjectWatch : IDisposable
    {
        private static readonly AsyncLocal<AcceleratorObjectWatch?> Current = new();
        private static int numberOfOpenWatches;

        private readonly Accelerator accelerator;
        private readonly AcceleratorObjectWatch? previous;
        private readonly List<WeakReference<AcceleratorObject>> objects = new();
        private int created;
        private int closed;

        internal AcceleratorObjectWatch(Accelerator accelerator)
        {
            this.accelerator = accelerator;
            previous = Open(Current.Value);
            Current.Value = this;
            Interlocked.Increment(ref numberOfOpenWatches);
        }

        /// <summary>
        /// True if there is a watch in any flow.
        /// </summary>
        internal static bool AnyOpen => Volatile.Read(ref numberOfOpenWatches) != 0;

        /// <summary>
        /// The number of objects created since the watch was opened, whatever has become of
        /// them.
        /// </summary>
        public int NumberCreated => Volatile.Read(ref created);

        /// <summary>
        /// Returns those of the created objects that are in use: neither disposed nor
        /// collected.
        /// </summary>
        /// <remarks>
        /// The result holds the objects: none of them is collected as long as somebody has it.
        /// </remarks>
        public AcceleratorObject[] GetLiveObjects()
        {
            lock (objects)
            {
                var result = new List<AcceleratorObject>(objects.Count);
                objects.RemoveAll(reference =>
                {
                    if (!reference.TryGetTarget(out var target) || target.IsDisposed)
                        return true;
                    result.Add(target);
                    return false;
                });
                return result.ToArray();
            }
        }

        /// <summary>
        /// Notes an object that the calling flow creates.
        /// </summary>
        internal static void Add(
            Accelerator accelerator,
            WeakReference<AcceleratorObject> reference)
        {
            for (var watch = Current.Value; watch is not null; watch = watch.previous)
            {
                if (watch.accelerator != accelerator || Volatile.Read(ref watch.closed) != 0)
                    continue;
                lock (watch.objects)
                {
                    // Those that are gone go, whenever the list would have to grow
                    if (watch.objects.Count == watch.objects.Capacity)
                    {
                        watch.objects.RemoveAll(it =>
                            !it.TryGetTarget(out var target) || target.IsDisposed);
                    }
                    watch.objects.Add(reference);
                }
                Interlocked.Increment(ref watch.created);
            }
        }

        /// <summary>
        /// Ends the watch. What it has counted stays.
        /// </summary>
        public void Dispose()
        {
            if (Interlocked.Exchange(ref closed, 1) != 0)
                return;
            Interlocked.Decrement(ref numberOfOpenWatches);
            Current.Value = Open(Current.Value);
        }

        private static AcceleratorObjectWatch? Open(AcceleratorObjectWatch? chain)
        {
            while (chain is not null && Volatile.Read(ref chain.closed) != 0)
                chain = chain.previous;
            return chain;
        }
    }

    partial class Accelerator
    {
        /// <summary>
        /// Counts the buffers, streams, kernels and other objects that the calling flow
        /// creates on this accelerator, until the result is disposed. Nested watches count
        /// both.
        /// </summary>
        public AcceleratorObjectWatch WatchNewObjects() => new(this);
    }
}
