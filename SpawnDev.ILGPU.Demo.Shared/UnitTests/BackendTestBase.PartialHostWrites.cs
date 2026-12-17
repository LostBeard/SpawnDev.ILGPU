using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    public abstract partial class BackendTestBase
    {
        static void PartialWritesCopyKernel(Index1D i, ArrayView<int> a, ArrayView<float> f, ArrayView<byte> b, ArrayView<int> o)
        {
            o[i * 3] = a[i];
            o[i * 3 + 1] = (int)f[i];
            o[i * 3 + 2] = b[i];
        }

        /// <summary>
        /// Host writes into parts of a buffer reach a kernel, and leave the rest alone. WebGL keeps a buffer in a texture of rows (up to
        /// 16,384 texels wide) and uploads only the texels a write touches: single elements, a row's end and start, whole rows, a range
        /// across rows, and byte writes that cover part of a texel.
        /// </summary>
        [TestMethod]
        public async Task PartialHostWrites_OnlyTheirRangeChanges_KernelReadsThem() => await RunTest(async accelerator =>
        {
            const int n = 50_000;
            var a = new int[n]; var f = new float[n]; var b = new byte[n];
            for (int i = 0; i < n; i++) { a[i] = i * 7; f[i] = i * 3; b[i] = (byte)(i * 5); }
            using var da = accelerator.Allocate1D(a); using var df = accelerator.Allocate1D(f); using var db = accelerator.Allocate1D(b);
            using var o = accelerator.Allocate1D<int>(n * 3);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<byte>, ArrayView<int>>(PartialWritesCopyKernel);
            var rnd = new Random(1217);
            (int At, int Count)[] ranges = { (0, 1), (n - 1, 1), (16383, 1), (16384, 1), (16380, 9), (8191, 2), (4095, 3), (16384, 16384), (20000, 25001), (1, 3), (777, 1) };
            for (int round = 0; round < 2; round++)
            {
                foreach (var (at, count) in ranges)
                {
                    var ia = new int[count]; var fa = new float[count]; var ba = new byte[count];
                    for (int k = 0; k < count; k++)
                    {
                        a[at + k] = ia[k] = rnd.Next(-1_000_000, 1_000_000);
                        f[at + k] = fa[k] = rnd.Next(-1_000_000, 1_000_000);
                        b[at + k] = ba[k] = (byte)rnd.Next(256);
                    }
                    da.View.SubView(at, count).CopyFromCPU(ia);
                    df.View.SubView(at, count).CopyFromCPU(fa);
                    db.View.SubView(at, count).CopyFromCPU(ba);
                }
                kernel(n, da.View, df.View, db.View, o.View);   // round 2 writes into textures a kernel has already read
                await accelerator.SynchronizeAsync();
                var got = await o.CopyToHostAsync();
                for (int i = 0; i < n; i++)
                    if (got[i * 3] != a[i] || got[i * 3 + 1] != (int)f[i] || got[i * 3 + 2] != b[i])
                        throw new Exception($"round {round}, element {i}: int {got[i * 3]} (expected {a[i]}), float {got[i * 3 + 1]} ({(int)f[i]}), byte {got[i * 3 + 2]} ({b[i]})");
            }
        });
    }
}
