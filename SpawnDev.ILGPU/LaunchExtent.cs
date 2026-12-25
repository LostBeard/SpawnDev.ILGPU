using global::ILGPU;

namespace SpawnDev.ILGPU;

/// <summary>What the browser backends check about the size of a launch before anything of it starts. The other backends do so in the launchers ILGPU makes.</summary>
internal static class LaunchExtent
{
    /// <summary>
    /// True for a launch without a thread, which does nothing. A negative size is a mistake: WebGPU took it as an unsigned number, thousands of millions of threads. An index of a kernel has 32 bits here,
    /// so that a longer launch would run its first threads only.
    /// </summary>
    /// <param name="dimension">An index or a <see cref="KernelConfig"/>.</param>
    /// <exception cref="ArgumentOutOfRangeException">A size is negative or over <see cref="int.MaxValue"/>.</exception>
    public static bool IsEmpty(object dimension) => dimension switch
    {
        Index1D i => IsEmpty(i.X, 1, 1),
        Index2D i => IsEmpty(i.X, i.Y, 1),
        Index3D i => IsEmpty(i.X, i.Y, i.Z),
        LongIndex1D i => IsEmpty(i.X, 1, 1),
        LongIndex2D i => IsEmpty(i.X, i.Y, 1),
        LongIndex3D i => IsEmpty(i.X, i.Y, i.Z),
        KernelConfig c => IsEmpty(c.GridDim.X, c.GridDim.Y, c.GridDim.Z),
        _ => false
    };

    /// <summary>Throws when the size is a mistake, see <see cref="IsEmpty(object)"/>.</summary>
    /// <param name="dimension">An index or a <see cref="KernelConfig"/>.</param>
    public static void Verify(object dimension) => IsEmpty(dimension);

    private static bool IsEmpty(long x, long y, long z)
    {
        if (x < 0 || y < 0 || z < 0 || x > int.MaxValue || y > int.MaxValue || z > int.MaxValue)
            throw new ArgumentOutOfRangeException("extent", $"A launch cannot have the size {x} x {y} x {z}.");
        return x == 0 || y == 0 || z == 0;
    }
}
