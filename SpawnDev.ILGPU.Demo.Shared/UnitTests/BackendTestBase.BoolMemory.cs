using System;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // `true` is the byte 1 in memory. Velocity wrote 255 (its registers have all bits of a lane set), so that `buffer[i] == true` or SequenceEqual on the host was false.
    public abstract partial class BackendTestBase
    {
        public struct BoolFields { public bool A; public byte B; public bool C; public int D; }

        static void BoolWriteKernel(Index1D i, ArrayView<int> v, ArrayView<bool> o) => o[i] = v[i] % 3 == 1;
        static void BoolFieldsKernel(Index1D i, ArrayView<int> v, ArrayView<BoolFields> o) => o[i] = new BoolFields { A = v[i] % 3 == 1, B = (byte)i.X, C = v[i] > 40, D = v[i] };
        static void BoolReadKernel(Index1D i, ArrayView<bool> v, ArrayView<BoolFields> s, ArrayView<int> o) => o[i] = (v[i] ? 1 : 0) + (s[i].A ? 10 : 20) + (s[i].C ? 100 : 200) + (v[i] == s[i].A ? 1000 : 0);

        [TestMethod]
        public async Task Bools_InMemory_AreOne() => await RunTest(async accelerator =>
        {
            const int n = 200; var values = Enumerable.Range(0, n).Select(i => i / 2).ToArray();
            using var v = accelerator.Allocate1D(values); using var b = accelerator.Allocate1D<bool>(n); using var s = accelerator.Allocate1D<BoolFields>(n); using var o = accelerator.Allocate1D<int>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<bool>>(BoolWriteKernel)(n, v.View, b.View);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<BoolFields>>(BoolFieldsKernel)(n, v.View, s.View);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<bool>, ArrayView<BoolFields>, ArrayView<int>>(BoolReadKernel)(n, b.View, s.View, o.View); await accelerator.SynchronizeAsync();
            var bools = MemoryMarshal.AsBytes((await b.CopyToHostAsync<bool>()).AsSpan()).ToArray(); var fields = await s.CopyToHostAsync<BoolFields>(); var read = await o.CopyToHostAsync<int>();
            for (int i = 0; i < n; i++)
            {
                byte a = (byte)(values[i] % 3 == 1 ? 1 : 0), c = (byte)(values[i] > 40 ? 1 : 0); var f = MemoryMarshal.AsBytes(new Span<BoolFields>(ref fields[i])).ToArray();
                if (bools[i] != a) throw new Exception($"element {i} of the bools is the byte {bools[i]}, expected {a}");
                if (f[0] != a || f[1] != (byte)i || f[2] != c || fields[i].D != values[i]) throw new Exception($"structure {i} has the bytes {f[0]}, {f[1]}, {f[2]}, expected {a}, {(byte)i}, {c}");
                int want = a + (a == 1 ? 10 : 20) + (c == 1 ? 100 : 200) + 1000; if (read[i] != want) throw new Exception($"thread {i} read {read[i]}, expected {want}");
            }
        });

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
