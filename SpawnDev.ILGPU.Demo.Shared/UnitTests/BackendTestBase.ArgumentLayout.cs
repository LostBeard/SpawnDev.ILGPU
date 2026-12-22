using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.ILGPU.WebGPU.Backend;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // WebGPU works out a kernel's argument layout at its first launch and reuses it (WebGPUBackend.ReuseArgumentLayout). What changes
    // from launch to launch must still be each launch's own: buffers, view starts and lengths (also of 8-bit elements, whose start
    // travels in elements) and scalars of every size. The launches are queued back to back, so a value of a neighbour would show.
    public abstract partial class BackendTestBase
    {
        public struct ArgumentLayoutBody
        {
            public ArrayView<int> V;
            public int K;
        }

        static void ArgumentLayoutPlainKernel(Index1D i, ArrayView1D<int, Stride1D.Dense> o, ArrayView<int> a, ArrayView<byte> b, int p, float f, long q)
            => o[i] = a[i] * p + b[i] + (int)(f * 4f) + (int)(q >> 30) + (int)a.Length * 1000;

        static void ArgumentLayoutStructKernel(Index1D i, ArrayView1D<int, Stride1D.Dense> o, ArgumentLayoutBody body, int p)
            => o[i] = body.V[i] * body.K + p;

        [TestMethod]
        public async Task ArgumentLayout_RelaunchesUseTheirOwnViewsAndScalars() => await RunTest(async accelerator =>
        {
            const int N = 64, Launches = 6, Size = 1024;
            var aData = new int[Size];
            var bData = new byte[Size];
            for (int i = 0; i < Size; i++) { aData[i] = i * 7 - 900; bData[i] = (byte)(i * 13 + 5); }
            using var aBuf = accelerator.Allocate1D(aData);
            using var bBuf = accelerator.Allocate1D(bData);
            var plain = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, ArrayView<int>, ArrayView<byte>, int, float, long>(ArgumentLayoutPlainKernel);
            var withStruct = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView1D<int, Stride1D.Dense>, ArgumentLayoutBody, int>(ArgumentLayoutStructKernel);

            async Task Run(string mode)
            {
                var outs = new MemoryBuffer1D<int, Stride1D.Dense>[Launches * 2];
                for (int k = 0; k < outs.Length; k++) outs[k] = accelerator.Allocate1D<int>(N);
                try
                {
                    for (int n = 0; n < Launches; n++)
                    {
                        plain(N, outs[2 * n].View, aBuf.View.SubView(n * 37, N + n).BaseView, bBuf.View.SubView(n * 29, N).BaseView, n - 2, n + 0.25f, ((long)n + 3) << 31);
                        withStruct(N, outs[2 * n + 1].View, new ArgumentLayoutBody { V = aBuf.View.SubView(n * 41, N).BaseView, K = n + 2 }, 100 - n);
                    }
                    for (int n = 0; n < Launches; n++)
                    {
                        var p = await outs[2 * n].CopyToHostAsync<int>();
                        var s = await outs[2 * n + 1].CopyToHostAsync<int>();
                        for (int i = 0; i < N; i++)
                        {
                            int wantP = aData[n * 37 + i] * (n - 2) + bData[n * 29 + i] + (n * 4 + 1) + (n + 3) * 2 + (N + n) * 1000;
                            int wantS = aData[n * 41 + i] * (n + 2) + 100 - n;
                            if (p[i] != wantP) throw new Exception($"{mode}: launch {n}, element {i}: {p[i]}, expected {wantP}");
                            if (s[i] != wantS) throw new Exception($"{mode}: struct launch {n}, element {i}: {s[i]}, expected {wantS}");
                        }
                    }
                }
                finally { foreach (var o in outs) o.Dispose(); }
            }

            if (accelerator is not WebGPUAccelerator webgpu)
            {
                await Run("default");
                return;
            }
            bool prevReuse = WebGPUBackend.ReuseArgumentLayout, prevVerify = WebGPUBackend.VerifyScalarPacking;
            try
            {
                WebGPUBackend.VerifyScalarPacking = false;
                WebGPUBackend.ReuseArgumentLayout = true;
                long before = webgpu.ArgumentLayoutReuses;
                await Run("reused layout");
                long reused = webgpu.ArgumentLayoutReuses - before;
                if (reused != Launches - 1) throw new Exception($"the layout was reused {reused} times, expected {Launches - 1} (every plain launch but the first)");
                WebGPUBackend.VerifyScalarPacking = true;
                await Run("reused layout, compared with a new one");
                WebGPUBackend.VerifyScalarPacking = false;
                WebGPUBackend.ReuseArgumentLayout = false;
                before = webgpu.ArgumentLayoutReuses;
                await Run("layout worked out at every launch");
                if (webgpu.ArgumentLayoutReuses != before) throw new Exception("the layout was reused with ReuseArgumentLayout off");
            }
            finally
            {
                WebGPUBackend.ReuseArgumentLayout = prevReuse;
                WebGPUBackend.VerifyScalarPacking = prevVerify;
            }
        });
    }
}
