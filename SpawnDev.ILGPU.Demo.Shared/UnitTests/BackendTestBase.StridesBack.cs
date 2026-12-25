using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    public abstract partial class BackendTestBase
    {
        static int StridesBack(int x, int y, int z)
        {
            int wrong = 0; var line = new Stride1D.General(new Index1D(3)); var rows = new Stride2D.General(new Index2D(2, 16)); var columns = new Stride2D.General(new Index2D(20, 3));
            var layers = new Stride3D.General(new Index3D(2, 16, 128)); var slices = new Stride3D.General(new Index3D(120, 20, 3)); var flat = new Stride3D.General(new Index3D(1, 8, 8));
            if (line.ReconstructFromElementIndex(line.ComputeElementIndex(new Index1D(x))).X != x) wrong |= 1;
            var i = new Index2D(x, y); var r = rows.ReconstructFromElementIndex(rows.ComputeElementIndex(i)); if (r.X != x || r.Y != y) wrong |= 2;
            r = columns.ReconstructFromElementIndex(columns.ComputeElementIndex(i)); if (r.X != x || r.Y != y) wrong |= 4;
            var k = new Index3D(x, y, z); var s = layers.ReconstructFromElementIndex(layers.ComputeElementIndex(k)); if (s.X != x || s.Y != y || s.Z != z) wrong |= 8;
            s = slices.ReconstructFromElementIndex(slices.ComputeElementIndex(k)); if (s.X != x || s.Y != y || s.Z != z) wrong |= 16;
            s = flat.ReconstructFromElementIndex(flat.ComputeElementIndex(new Index3D(x, 0, z))); if (s.X != x || s.Y != 0 || s.Z != z) wrong |= 32;
            var l = layers.ReconstructFromElementIndex((long)layers.ComputeElementIndex(k)); if (l.X != x || l.Y != y || l.Z != z) wrong |= 64;
            return wrong;
        }
        static void StridesBackKernel(Index1D i, ArrayView<int> o) => o[i] = StridesBack(i.X % 5, i.X / 5 % 6, i.X / 30);

        [TestMethod]
        public async Task Strides_General_ElementBackToIndex() => await RunTest(async accelerator =>
        {
            const int n = 5 * 6 * 4; using var o = accelerator.Allocate1D<int>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(StridesBackKernel)(n, o.View); await accelerator.SynchronizeAsync(); var got = await o.CopyToHostAsync<int>();
            for (int i = 0; i < n; i++)
            {
                int host = StridesBack(i % 5, i / 5 % 6, i / 30); if (host != 0) throw new Exception($"host: index {i} does not come back, strides {host:x}");
                if (got[i] != 0) throw new Exception($"kernel: index {i} does not come back, strides {got[i]:x}");
            }
        });
    }
}
