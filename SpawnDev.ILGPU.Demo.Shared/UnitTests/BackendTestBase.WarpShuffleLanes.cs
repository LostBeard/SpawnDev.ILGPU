using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // AcceleratorRequirementsExtensions.SupportsWarpShuffleLanes (5.4.57): shuffles within aligned groups of N lanes, the
    // shape SpawnDev.ILGPU.ML's register attention / GEMV / GQA kernels use (lane = tid & 31, ShuffleXor offsets below 32,
    // no Warp.WarpSize). It must hold on a device whose subgroup is a multiple of N wide, not only exactly N: a 64-wide RX
    // 590 reported WarpSize 64 in 5.4.56, ML's SupportsWarpShuffle(acc, 32) gates turned false, and FLUX's VAE attention
    // fell to a kernel slow enough to hang the device. Self-consistency on every lane: for each N the device claims, an
    // xor butterfly over tid & (N - 1), in N-thread groups and in 64-thread groups (several N-lane groups per subgroup),
    // gives every thread the sum of its aligned N-lane group.
    public abstract partial class BackendTestBase
    {
        static void WarpLanesXorSumKernel(ArrayView<int> data, ArrayView<int> output, int lanes)
        {
            int g = Grid.GlobalIndex.X;
            int v = data[g];
            for (int offset = lanes >> 1; offset > 0; offset >>= 1)
                v += Warp.ShuffleXor(v, offset);
            output[g] = v;
        }

        [TestMethod]
        public async Task WarpShuffleLanes_AlignedLaneGroups_SumAsClaimed() => await RunTest(async accelerator =>
        {
            var claimed = new System.Collections.Generic.List<int>();
            var errors = new System.Collections.Generic.List<string>();
            // loaded only when a lane count is claimed: a device without shuffles cannot compile it (NVIDIA's OpenCL)
            Action<KernelConfig, ArrayView<int>, ArrayView<int>, int>? kernel = null;
            foreach (int lanes in new[] { 64, 32, 16, 8, 4 })
            {
                if (!accelerator.SupportsWarpShuffleLanes(lanes)) continue;
                claimed.Add(lanes);
                kernel ??= accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>, int>(WarpLanesXorSumKernel);
                foreach (int groupSize in new[] { lanes, 64 })
                {
                    if (groupSize < lanes || groupSize % lanes != 0 || groupSize > accelerator.MaxNumThreadsPerGroup) continue;
                    int groups = 4, n = groupSize * groups;
                    var data = new int[n];
                    for (int i = 0; i < n; i++) data[i] = i * 7 + 3;
                    using var dData = accelerator.Allocate1D(data);
                    using var dOut = accelerator.Allocate1D<int>(n);
                    kernel(new KernelConfig(groups, groupSize), dData.View, dOut.View, lanes);
                    var got = await dOut.CopyToHostAsync<int>();
                    for (int i = 0; i < n && errors.Count < 4; i++)
                    {
                        int start = i - (i % lanes); // aligned lane group (groupSize is a multiple of lanes)
                        int want = 0;
                        for (int k = 0; k < lanes; k++) want += data[start + k];
                        if (got[i] != want) errors.Add($"lanes {lanes}, group {groupSize}: [{i}] = {got[i]}, want {want}");
                    }
                }
            }
            Console.WriteLine($"[report] {accelerator.AcceleratorType} WarpSize {accelerator.WarpSize}: SupportsWarpShuffleLanes for {(claimed.Count == 0 ? "none" : string.Join(", ", claimed))}");
            // a fixed warp that shuffles must at least promise its own width (Intel's OpenCL chooses a width for each kernel: its device has none)
            if (accelerator.Device.WarpSize > 0 && accelerator.SupportsWarpShuffle() && accelerator.WarpSize <= 64 && !accelerator.SupportsWarpShuffleLanes(accelerator.WarpSize))
                errors.Add($"SupportsWarpShuffle() but not SupportsWarpShuffleLanes({accelerator.WarpSize})");
            if (errors.Count > 0) throw new Exception(string.Join("; ", errors));
        });
    }
}
