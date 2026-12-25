using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.PTX;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;

/// <summary>
/// CUDA's reductions and scans over a group (PTXGroupExtensions, PTXWarpExtensions), run on the CPU accelerator with warps of 32 threads as on an NVIDIA GPU: no GPU is needed.
/// This project compiles the library's own two files. A real GPU often hides a fault in the order of the threads: until 5.4.99 a scan could give the first warp's sum as its left boundary.
/// </summary>
public class CudaGroupFunctionTests
{
    const int Results = 14, Groups = 2;
    static int Value(int group, int thread) => (group * 5 + thread * 7) % 11 - 3;

    static void Kernel(ArrayView<int> o)
    {
        int at = Grid.GlobalIndex.X * Results, v = Value(Grid.IdxX, Group.IdxX);
        o[at] = PTXGroupExtensions.InclusiveScanWithBoundaries<int, AddInt32>(v, out var inclusive);
        o[at + 1] = inclusive.LeftBoundary; o[at + 2] = inclusive.RightBoundary;
        o[at + 3] = PTXGroupExtensions.ExclusiveScanWithBoundaries<int, AddInt32>(v, out var exclusive);
        o[at + 4] = PTXGroupExtensions.ExclusiveScanNextIteration<int, AddInt32>(100, exclusive.RightBoundary, v);
        o[at + 5] = PTXGroupExtensions.AllReduce<int, AddInt32>(v);
        o[at + 6] = PTXGroupExtensions.AllReduce<int, MinInt32>(v);
        o[at + 7] = PTXGroupExtensions.InclusiveScan<int, MaxInt32>(v);
        o[at + 8] = PTXGroupExtensions.ExclusiveScanWithTotal<int, MaxInt32>(v, out int largest);
        o[at + 9] = largest;
        // scans in a loop: the shared memory of one round is written again while a slow warp may still read it
        int left = 1000, last = 0;
        for (int round = 0; round < 3; round++)
        {
            last = left + PTXGroupExtensions.ExclusiveScanWithTotal<int, AddInt32>(v * (round + 1) + round, out int total);
            left += total;
        }
        o[at + 10] = last; o[at + 11] = left;
        o[at + 12] = (int)(PTXGroupExtensions.ExclusiveScanWithTotal<long, AddInt64>(v * 0x1_0000_0001L, out long wide) >> 32) + (int)(wide >> 32) * 1000;
        o[at + 13] = exclusive.LeftBoundary;
    }

    /// <summary>Groups of 1 to 128 threads (four warps), the last warp full or not.</summary>
    [TestMethod]
    public async Task ScansAndReductions_AllGroupSizes()
    {
        using var context = Context.Create(builder => builder.CPU(new CPUDevice(32, 4, 1)).EnableAlgorithms());
        using var accelerator = context.CreateCPUAccelerator(0);
        if (accelerator.WarpSize != 32) throw new Exception($"warps of {accelerator.WarpSize} threads, not 32");
        var kernel = accelerator.LoadStreamKernel<ArrayView<int>>(Kernel);
        var wrong = new List<string>();
        foreach (int size in new[] { 1, 2, 3, 7, 16, 31, 32, 33, 47, 63, 64, 65, 95, 96, 97, 100, 127, 128 })
        {
            using var output = accelerator.Allocate1D<int>(Groups * size * Results);
            output.MemSetToZero();
            kernel(new KernelConfig(Groups, size), output.View);
            var got = await output.CopyToHostAsync<int>();
            for (int g = 0; g < Groups; g++)
            {
                var v = Enumerable.Range(0, size).Select(t => Value(g, t)).ToArray();
                int sum = v.Sum();
                for (int t = 0; t < size; t++)
                {
                    int before = v.Take(t).Sum();
                    long wide = before * 0x1_0000_0001L, all = sum * 0x1_0000_0001L;
                    int[] want =
                    [
                        before + v[t], v[0], sum, before, 100 + sum, sum, v.Min(), v.Take(t + 1).Max(), t == 0 ? int.MinValue : v.Take(t).Max(), v.Max(),
                        1000 + sum * 3 + size + before * 3 + t * 2, 1000 + sum * 6 + size * 3, (int)(wide >> 32) + (int)(all >> 32) * 1000, v[0]
                    ];
                    for (int k = 0; k < Results; k++)
                        if (got[(g * size + t) * Results + k] != want[k]) wrong.Add($"{size} threads, group {g}, thread {t}, result {k}: {got[(g * size + t) * Results + k]}, expected {want[k]}");
                }
            }
        }
        if (wrong.Count > 0) throw new Exception($"{wrong.Count} wrong: {string.Join("; ", wrong.Take(8))}");
    }
}
