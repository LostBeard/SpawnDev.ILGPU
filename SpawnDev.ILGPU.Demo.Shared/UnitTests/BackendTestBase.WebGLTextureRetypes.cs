using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGL;
using SpawnDev.UnitTesting;
using Half = ILGPU.Half;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // WebGL keeps a buffer in a texture whose format is the type the last kernel bound it as (R32F float, R32I int and every
    // sub-word type). A kernel binding it as another type re-creates the texture and re-uploads the whole buffer
    // (WebGLAccelerator.BufferRetypeCount counts it). A decoder's KV cache must not pay that per step: every kernel that
    // writes it (StoreImpl / QkvPostImpl shapes, output-only there) and every kernel that reads it (ScoresImpl / PvImpl)
    // binds a Half cache as R32I. 2026-12-02 (a flip per step was suspected and measured here).
    public abstract partial class BackendTestBase
    {
        static void RetypeWriteFloatKernel(Index1D i, ArrayView<float> x) => x[i] = i * 0.5f;
        static void RetypeReadBitsKernel(Index1D i, ArrayView<int> bits, ArrayView<int> o) => o[i] = bits[i];

        [TestMethod]
        public async Task WebGLTextureRetypes_KvCacheLoop_NoneAfterWarmUp_TypePunCounted() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType != AcceleratorType.WebGL)
                throw new UnsupportedTestException("WebGL-only: counts WebGL texture-format changes");

            // the decoder's loop: a 128 x 1024 Half cache written by a store kernel, read by two others, step after step
            const int kvC = 128, maxSeq = 1024, steps = 8;
            using var kc = accelerator.Allocate1D<Half>((long)kvC * maxSeq);
            using var vc = accelerator.Allocate1D<Half>((long)kvC * maxSeq);
            using var kb = accelerator.Allocate1D<float>(kvC);
            using var vb = accelerator.Allocate1D<float>(kvC);
            using var pos = accelerator.Allocate1D<int>(1);
            using var q = accelerator.Allocate1D<float>(kvC);
            using var w = accelerator.Allocate1D<float>(steps);
            using var scores = accelerator.Allocate1D<float>(steps);
            using var sums = accelerator.Allocate1D<float>(kvC);
            kc.MemSetToZero();   // as a cache is often cleared first: created as a float texture by the memset
            var kStore = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView1D<Half, Stride1D.Dense>,
                ArrayView1D<Half, Stride1D.Dense>, ArrayView<int>, int, int>(SwKvStoreHalfKernel);
            var kDot = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView1D<Half, Stride1D.Dense>, ArrayView<float>, int, int>(SwDotRowsHalfKernel);
            var kSum = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView1D<Half, Stride1D.Dense>, ArrayView<float>, int, int, int>(SwColumnSumsHalfKernel);
            void Step(int s)
            {
                pos.CopyFromCPU(new[] { maxSeq - steps + s });
                kStore(kvC, kb.View, vb.View, kc.View, vc.View, pos.View, kvC, maxSeq);
                kDot(s + 1, q.View, kc.View, scores.View, kvC, maxSeq - steps);
                kSum(kvC, w.View, vc.View, sums.View, kvC, s + 1, maxSeq - steps);
            }
            Step(0);   // warm-up: the memset-created cache takes its kernel type once
            await accelerator.SynchronizeAsync();
            long before = WebGLAccelerator.BufferRetypeCount;
            for (int s = 1; s < steps; s++) Step(s);
            await accelerator.SynchronizeAsync();
            long loopRetypes = WebGLAccelerator.BufferRetypeCount - before;
            if (loopRetypes != 0)
                throw new Exception($"{loopRetypes} texture-format changes in {steps - 1} decoder steps (expected 0): a buffer every kernel " +
                    "binds as one type re-uploaded its whole texture per step");

            // the counter itself: a real pun (one buffer bound as float by one kernel, as int bits by the next) changes the format
            // each time the binding type changes
            using var x = accelerator.Allocate1D<float>(256);
            using var o = accelerator.Allocate1D<int>(256);
            var write = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>>(RetypeWriteFloatKernel);
            var read = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(RetypeReadBitsKernel);
            write(256, x.View);
            await accelerator.SynchronizeAsync();
            long punBefore = WebGLAccelerator.BufferRetypeCount;
            for (int r = 0; r < 3; r++)
            {
                read(256, x.View.BaseView.Cast<int>(), o.View);
                write(256, x.View);
            }
            await accelerator.SynchronizeAsync();
            long punRetypes = WebGLAccelerator.BufferRetypeCount - punBefore;
            if (punRetypes < 6)
                throw new Exception($"a buffer bound as float and as int in turn changed format {punRetypes} times in 6 bindings (expected 6): " +
                    "the counter does not see format changes");
            var bits = await o.CopyToHostAsync<int>();
            for (int i = 0; i < 256; i++)
                if (bits[i] != BitConverter.SingleToInt32Bits(i * 0.5f))
                    throw new Exception($"bits[{i}] = 0x{bits[i]:X8}, expected the float {i * 0.5f}'s bits: a format change lost data");
            Console.WriteLine($"[report] decoder loop: {loopRetypes} format changes in {steps - 1} steps; float/int pun: {punRetypes} in 6 bindings");
        });
    }
}
