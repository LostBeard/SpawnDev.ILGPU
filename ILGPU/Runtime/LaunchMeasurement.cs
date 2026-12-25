// ---------------------------------------------------------------------------------------
//                                    SpawnDev.ILGPU
//
// File: LaunchMeasurement.cs
//
// This file is part of the SpawnDev ILGPU fork and is distributed under the University of
// Illinois Open Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Backends;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

namespace ILGPU.Runtime
{
    partial class Accelerator
    {
        private MarkerLaunchMeasurement? launchMeasurement;

        /// <summary>The measurement of this accelerator with markers that is running, or null.</summary>
        internal MarkerLaunchMeasurement? CurrentLaunchMeasurement => Volatile.Read(ref launchMeasurement);

        /// <summary>
        /// Measures how long the device takes for each launch of a kernel on this accelerator, on all of its streams, until the result
        /// is disposed: <c>using var measurement = accelerator.MeasureLaunches(); ... Console.WriteLine(await measurement.TakeAsync());</c>
        /// </summary>
        /// <remarks>
        /// OpenCL needs a context with <see cref="Context.Builder.Profiling"/>, WebGPU a device with timestamp queries. WebGL cannot
        /// measure a launch. On a device that also works for another stream or program the times include that work. Launches are
        /// somewhat slower while they are measured, and as fast as before afterwards.
        /// </remarks>
        /// <exception cref="NotSupportedException">This accelerator cannot measure launches.</exception>
        /// <exception cref="InvalidOperationException">They are being measured already.</exception>
        public virtual LaunchMeasurement MeasureLaunches() =>
            throw new NotSupportedException($"{AcceleratorType} cannot measure launches");

        /// <summary>Measures with profiling markers. The backend calls the measurement at each launch.</summary>
        private protected LaunchMeasurement MeasureLaunchesWithMarkers()
        {
            var measurement = new MarkerLaunchMeasurement(this);
            return Interlocked.CompareExchange(ref launchMeasurement, measurement, null) is null
                ? measurement
                : throw new InvalidOperationException("The launches of this accelerator are being measured already");
        }

        internal void EndLaunchMeasurement(MarkerLaunchMeasurement measurement) =>
            Interlocked.CompareExchange(ref launchMeasurement, null, measurement);
    }

    /// <summary>One launch of a kernel and the time the device took for it.</summary>
    /// <param name="Kernel">The name of the kernel method.</param>
    /// <param name="Grid">The number of groups in each dimension.</param>
    /// <param name="Group">The number of threads of a group in each dimension.</param>
    /// <param name="Duration">The time on the device.</param>
    public sealed record MeasuredLaunch(string Kernel, Index3D Grid, Index3D Group, TimeSpan Duration)
    {
        /// <summary>The number of threads, those of a last group that has less to do included.</summary>
        public long NumThreads => Grid.LongSize * Group.LongSize;

        /// <summary>Returns the kernel, its threads and its time.</summary>
        public override string ToString() =>
            FormattableString.Invariant($"{Kernel}: {Duration.TotalMilliseconds:F3} ms, {NumThreads} threads in {Grid.LongSize} groups");
    }

    /// <summary>All measured launches of one kernel.</summary>
    /// <param name="Kernel">The name of the kernel method.</param>
    /// <param name="Count">The number of launches.</param>
    /// <param name="Total">The time of all launches.</param>
    /// <param name="Longest">The launch that took longest.</param>
    public sealed record MeasuredKernel(string Kernel, int Count, TimeSpan Total, MeasuredLaunch Longest);

    /// <summary>The launches of an accelerator that were measured. See <see cref="Accelerator.MeasureLaunches"/>.</summary>
    public sealed class LaunchReport
    {
        /// <summary>Constructs a new report.</summary>
        /// <param name="launches">The launches in their order.</param>
        public LaunchReport(IReadOnlyList<MeasuredLaunch> launches)
        {
            Launches = launches ?? throw new ArgumentNullException(nameof(launches));
            Longest = launches.MaxBy(launch => launch.Duration);
            Total = new TimeSpan(launches.Sum(launch => launch.Duration.Ticks));
            Kernels = launches
                .GroupBy(launch => launch.Kernel)
                .Select(group => new MeasuredKernel(
                    group.Key,
                    group.Count(),
                    new TimeSpan(group.Sum(launch => launch.Duration.Ticks)),
                    group.MaxBy(launch => launch.Duration)!))
                .OrderByDescending(kernel => kernel.Total)
                .ToList();
        }

        /// <summary>The launches in their order.</summary>
        public IReadOnlyList<MeasuredLaunch> Launches { get; }

        /// <summary>The launches by kernel, the largest total time first.</summary>
        public IReadOnlyList<MeasuredKernel> Kernels { get; }

        /// <summary>
        /// The launch that took longest, or null if there was none. A graphics card that also drives the screen is reset when a
        /// launch takes too long (two seconds on Windows).
        /// </summary>
        public MeasuredLaunch? Longest { get; }

        /// <summary>The sum of all times.</summary>
        public TimeSpan Total { get; }

        /// <summary>Returns a table with one line per kernel.</summary>
        public override string ToString()
        {
            var result = new StringBuilder();
            result.Append(FormattableString.Invariant($"{Launches.Count} launches, {Total.TotalMilliseconds:F3} ms"));
            if (Longest != null)
                result.Append("; longest ").Append(Longest);
            foreach (var kernel in Kernels)
            {
                result.AppendLine();
                result.Append(FormattableString.Invariant(
                    $"  {kernel.Kernel}: {kernel.Count} x, total {kernel.Total.TotalMilliseconds:F3} ms, longest {kernel.Longest.Duration.TotalMilliseconds:F3} ms"));
            }
            return result.ToString();
        }
    }

    /// <summary>
    /// Measures the launches of an accelerator until it is disposed. See <see cref="Accelerator.MeasureLaunches"/>.
    /// </summary>
    public abstract class LaunchMeasurement : IDisposable
    {
        /// <summary>Waits for the launches so far and returns those that no report had yet.</summary>
        public abstract Task<LaunchReport> TakeAsync();

        /// <summary>Stops measuring.</summary>
        public void Dispose()
        {
            Dispose(true);
            GC.SuppressFinalize(this);
        }

        /// <summary>Stops measuring.</summary>
        /// <param name="disposing">True, if called by <see cref="Dispose()"/>.</param>
        protected abstract void Dispose(bool disposing);
    }

    /// <summary>
    /// Measures with a profiling marker in front of each launch and one behind it, or with one that knows the launch's own time.
    /// </summary>
    internal sealed class MarkerLaunchMeasurement : LaunchMeasurement
    {
        /// <summary>So many launches wait for their times at most: a marker is an object of the driver.</summary>
        private const int MaxPending = 1024;

        private readonly Accelerator accelerator;
        private readonly object syncRoot = new object();
        private readonly Queue<(string Kernel, Index3D Grid, Index3D Group, ProfilingMarker? Start, ProfilingMarker End)> pending =
            new Queue<(string, Index3D, Index3D, ProfilingMarker?, ProfilingMarker)>();
        private List<MeasuredLaunch> measured = new List<MeasuredLaunch>();

        public MarkerLaunchMeasurement(Accelerator accelerator)
        {
            this.accelerator = accelerator;
        }

        /// <summary>Called in front of a launch.</summary>
        public ProfilingMarker Begin(AcceleratorStream stream) => stream.MarkLaunch();

        /// <summary>Called behind a launch.</summary>
        public void End(AcceleratorStream stream, Kernel kernel, Index3D grid, Index3D group, ProfilingMarker start) =>
            Add(kernel, grid, group, stream.MarkLaunch(), start);

        /// <summary>Called behind a launch with a marker that knows the launch's own time.</summary>
        public void Add(Kernel kernel, Index3D grid, Index3D group, ProfilingMarker end, ProfilingMarker? start = null)
        {
            lock (syncRoot)
            {
                pending.Enqueue((kernel.CompiledKernel.SourceMethod.Name, grid, group, start, end));
                if (pending.Count >= MaxPending)
                    Measure(MaxPending / 2);
            }
        }

        private void Measure(int count)
        {
            for (; count > 0; --count)
            {
                var (kernel, grid, group, start, end) = pending.Dequeue();
                using (start)
                using (end)
                    measured.Add(new MeasuredLaunch(kernel, grid, group, start is null ? end.MeasureLaunch() : end - start));
            }
        }

        private LaunchReport Take()
        {
            lock (syncRoot)
            {
                Measure(pending.Count);
                var launches = measured;
                measured = new List<MeasuredLaunch>();
                return new LaunchReport(launches);
            }
        }

        public override Task<LaunchReport> TakeAsync() => Task.Run(Take);

        protected override void Dispose(bool disposing)
        {
            accelerator.EndLaunchMeasurement(this);
            lock (syncRoot)
            {
                while (pending.Count > 0)
                {
                    var (_, _, _, start, end) = pending.Dequeue();
                    start?.Dispose();
                    end.Dispose();
                }
            }
        }
    }
}
