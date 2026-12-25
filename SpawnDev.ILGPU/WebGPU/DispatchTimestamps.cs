namespace SpawnDev.ILGPU.WebGPU
{
    /// <summary>
    /// One eager WebGPU dispatch timed on the GPU (<see cref="Backend.WebGPUBackend.EnableDispatchTimestamps"/>).
    /// </summary>
    /// <param name="Kernel">The kernel method name (the pipeline label).</param>
    /// <param name="GroupSize">The workgroup size the kernel was compiled or dispatched with (threads in X).</param>
    /// <param name="WorkgroupsX">Workgroups dispatched in X.</param>
    /// <param name="WorkgroupsY">Workgroups dispatched in Y.</param>
    /// <param name="WorkgroupsZ">Workgroups dispatched in Z.</param>
    /// <param name="GpuNs">GPU time of the dispatch's compute pass in nanoseconds (end minus begin timestamp), or -1 when the
    /// timestamps were unavailable. Chrome quantizes timestamps to 100 microseconds unless it runs with
    /// <c>--enable-webgpu-developer-features</c>, so a short dispatch can read 0 there.</param>
    public sealed record DispatchTimestamp(string Kernel, int GroupSize, uint WorkgroupsX, uint WorkgroupsY, uint WorkgroupsZ, double GpuNs);

    /// <summary>GPU time per kernel over the drained dispatches, sorted by <see cref="TotalNs"/> descending.</summary>
    public sealed record KernelGpuTime(string Kernel, int Count, double TotalNs, double MaxNs)
    {
        /// <summary>Mean GPU time per dispatch in nanoseconds.</summary>
        public double MeanNs => Count > 0 ? TotalNs / Count : 0;
    }

    /// <summary>
    /// What <see cref="WebGPUAccelerator.DrainDispatchTimestampsAsync"/> returns: every eager dispatch timed since the last
    /// drain, in dispatch order, and the same totalled per kernel.
    /// </summary>
    public sealed class DispatchTimestampReport
    {
        /// <summary>False when the device lacks the <c>timestamp-query</c> feature (nothing is timed then).</summary>
        public bool Supported { get; init; }
        /// <summary>The timed dispatches, in dispatch order.</summary>
        public IReadOnlyList<DispatchTimestamp> Dispatches { get; init; } = System.Array.Empty<DispatchTimestamp>();
        /// <summary>GPU time per kernel, largest total first.</summary>
        public IReadOnlyList<KernelGpuTime> Kernels { get; init; } = System.Array.Empty<KernelGpuTime>();
        /// <summary>Sum of every valid dispatch's GPU time in nanoseconds.</summary>
        public double TotalGpuNs { get; init; }
        /// <summary>A problem reading the timestamps back (a failed map, a dispatch count mismatch), or null.</summary>
        public string? Error { get; init; }
        /// <summary>The number of the first dispatch here, among all that this accelerator has timed.</summary>
        internal long First { get; init; }

        /// <summary>A readable per-kernel table: kernel, count, total ms, mean ms, max ms, share of the total.</summary>
        public override string ToString()
        {
            var sb = new System.Text.StringBuilder();
            sb.Append($"GPU time {TotalGpuNs / 1e6:F2} ms over {Dispatches.Count} dispatches");
            if (Error != null) sb.Append($" (error: {Error})");
            sb.AppendLine();
            foreach (var k in Kernels)
                sb.AppendLine($"  {k.Kernel}: {k.Count} x, total {k.TotalNs / 1e6:F3} ms, mean {k.MeanNs / 1e6:F3} ms, max {k.MaxNs / 1e6:F3} ms ({(TotalGpuNs > 0 ? 100.0 * k.TotalNs / TotalGpuNs : 0):F1}%)");
            return sb.ToString();
        }
    }
}
