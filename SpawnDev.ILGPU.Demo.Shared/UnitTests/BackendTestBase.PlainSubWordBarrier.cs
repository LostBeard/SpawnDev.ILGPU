using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Geordi (Codecs WebP RD stages): each lane writes its own block of an [ExclusiveWordWrites] byte scratch, the group
    // barriers, then lane 0 reads every lane's block. With the opt-in the stores are PLAIN storage writes on WebGPU, so the
    // barrier must order storage memory: Group.Barrier() emits workgroupBarrier + storageBarrier; the predicate barriers
    // (BarrierOr / And / PopCount) emitted workgroupBarrier only until 5.4.66.
    public abstract partial class BackendTestBase
    {
        // One kernel per barrier kind: a barrier under a branch on a storage value is non-uniform control flow, which WGSL rejects.
        static void PlainSubWordBarrierKernel([ExclusiveWordWrites] ArrayView<byte> s, ArrayView<int> o)
        {
            int g = Grid.IdxX, l = Group.IdxX, n = Group.DimX;
            int b = (g * n + l) * 4;   // each lane's own 4-byte word
            for (int k = 0; k < 4; k++) s[b + k] = (byte)(l * 4 + k + g);
            Group.Barrier();
            if (l == 0)
            {
                int sum = 0;
                for (int i = 0; i < n * 4; i++) sum += s[g * n * 4 + i];
                o[g] = sum;
            }
        }

        static void PlainSubWordBarrierOrKernel([ExclusiveWordWrites] ArrayView<byte> s, ArrayView<int> o)
        {
            int g = Grid.IdxX, l = Group.IdxX, n = Group.DimX;
            int b = (g * n + l) * 4;
            for (int k = 0; k < 4; k++) s[b + k] = (byte)(l * 4 + k + g);
            bool any = Group.BarrierOr(l == 3);
            if (l == 0)
            {
                int sum = 0;
                for (int i = 0; i < n * 4; i++) sum += s[g * n * 4 + i];
                o[g] = any ? sum : -1;
            }
        }

        [TestMethod(Timeout = 120000)]
        public async Task PlainSubWord_ExclusiveWritesVisibleAfterGroupBarriers() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL)
                throw new UnsupportedTestException("WebGL: no group barriers with more than one thread per group");
            const int groups = 33, lanes = 64;
            var kernels = new (string Name, Action<KernelConfig, ArrayView<byte>, ArrayView<int>> Kernel)[]
            {
                ("Group.Barrier", accelerator.LoadStreamKernel<ArrayView<byte>, ArrayView<int>>(PlainSubWordBarrierKernel)),
                ("Group.BarrierOr", accelerator.LoadStreamKernel<ArrayView<byte>, ArrayView<int>>(PlainSubWordBarrierOrKernel)),
            };
            foreach (var (name, k) in kernels)
            {
                using var s = accelerator.Allocate1D<byte>(groups * lanes * 4);
                using var o = accelerator.Allocate1D<int>(groups);
                k(new KernelConfig(groups, lanes), s.View, o.View);
                var got = await o.CopyToHostAsync<int>();
                for (int g = 0; g < groups; g++)
                {
                    int want = 0;
                    for (int i = 0; i < lanes * 4; i++) want += (byte)(i + g);
                    if (got[g] != want)
                        throw new Exception($"{name}: group {g} lane 0 read {got[g]}, expected {want} (another lane's plain writes not visible)");
                }
            }
        });
    }
}
