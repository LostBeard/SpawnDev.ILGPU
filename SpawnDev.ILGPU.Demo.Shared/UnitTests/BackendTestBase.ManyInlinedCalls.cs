using System;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // A packed dot product is a helper of the backend: its calls are inlined after the general optimizations, each one splits its
    // block, and nothing joins the blocks before the structures are lowered. So a kernel of many dot products is a chain of
    // thousands of blocks. A 16-byte value loaded before them and read behind them was looked up with one nested call per block
    // (SSABuilder.ValueContainer.GetValueRecursive), and the PROCESS ended with a stack overflow (Tuvok's prompt kernels for
    // SpawnDev.ILGPU.ML, 2026-12-31: 4,339 frames).
    public abstract partial class BackendTestBase
    {
        public struct ManyCallsFour { public int A; public int B; public int C; public int D; }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static uint ManyCalls8(uint v, uint one)
        {
            v = IntrinsicMath.Dot4U8Packed(one, one, v); v = IntrinsicMath.Dot4U8Packed(one, one, v);
            v = IntrinsicMath.Dot4U8Packed(one, one, v); v = IntrinsicMath.Dot4U8Packed(one, one, v);
            v = IntrinsicMath.Dot4U8Packed(one, one, v); v = IntrinsicMath.Dot4U8Packed(one, one, v);
            v = IntrinsicMath.Dot4U8Packed(one, one, v); return IntrinsicMath.Dot4U8Packed(one, one, v);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static uint ManyCalls64(uint v, uint one)
        {
            v = ManyCalls8(v, one); v = ManyCalls8(v, one); v = ManyCalls8(v, one); v = ManyCalls8(v, one);
            v = ManyCalls8(v, one); v = ManyCalls8(v, one); v = ManyCalls8(v, one); return ManyCalls8(v, one);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static uint ManyCalls512(uint v, uint one)
        {
            v = ManyCalls64(v, one); v = ManyCalls64(v, one); v = ManyCalls64(v, one); v = ManyCalls64(v, one);
            v = ManyCalls64(v, one); v = ManyCalls64(v, one); v = ManyCalls64(v, one); return ManyCalls64(v, one);
        }

        // 1,024 dot products of 4 each between the load and its use
        static void ManyInlinedCallsKernel(Index1D i, ArrayView<ManyCallsFour> x, ArrayView<int> o)
        {
            var before = x.AsAligned16()[i];
            uint v = ManyCalls512(ManyCalls512((uint)before.A, (uint)before.D), (uint)before.D);
            o[i] = (int)v + before.B * 3 - before.C;
        }

        [TestMethod]
        public async Task Kernel_WithManyInlinedCalls_NeedsNoDeepStack() => await RunTest(async accelerator =>
        {
            Action<Index1D, ArrayView<ManyCallsFour>, ArrayView<int>>? kernel = null;
            if (OperatingSystem.IsBrowser())
                kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ManyCallsFour>, ArrayView<int>>(ManyInlinedCallsKernel);
            else
            {
                // a quarter of the usual stack: with one nested call per block these 1,024 did not fit
                Exception? failed = null;
                var thread = new Thread(() =>
                {
                    try
                    {
                        accelerator.Bind();
                        kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ManyCallsFour>, ArrayView<int>>(ManyInlinedCallsKernel);
                    }
                    catch (Exception e) { failed = e; }
                }, 256 * 1024);
                thread.Start(); thread.Join();
                accelerator.Bind();
                if (failed != null) throw new Exception($"compiling failed: {failed.GetType().Name}: {failed.Message}", failed);
            }
            var x = new ManyCallsFour[7];
            for (int i = 0; i < x.Length; i++) x[i] = new() { A = i * 11, B = i + 5, C = 1000 - i, D = 0x01010101 };
            using var input = accelerator.Allocate1D(x);
            using var output = accelerator.Allocate1D<int>(x.Length);
            kernel!((Index1D)x.Length, input.View, output.View);
            await accelerator.SynchronizeAsync();
            var got = await output.CopyToHostAsync<int>();
            for (int i = 0; i < x.Length; i++)
            {
                int want = x[i].A + 4096 + x[i].B * 3 - x[i].C;
                if (got[i] != want) throw new Exception($"[{i}]: {got[i]}, expected {want}");
            }
        });
    }
}
