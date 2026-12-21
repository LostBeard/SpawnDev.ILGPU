using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.Wasm;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    public abstract partial class BackendTestBase
    {
        static void OrderedOpsBusyKernel(Index1D i, ArrayView<float> x, ArrayView<float> y)
        {
            float v = x[i];
            for (int k = 0; k < 2000; k++) v = v * 0.999f + 0.5f;
            y[i] = v;
        }

        /// <summary>
        /// Wasm: 2,000 host writes and a device copy queued behind a running dispatch land in order, and run at a shallow stack. They were one
        /// task each awaiting the one before, so they completed as a 2,000-deep chain of inline continuations: AOT overflowed the Wasm stack
        /// ("Maximum call stack size exceeded", SpawnDev.ILGPU.ML's SD Turbo UNet upload, Tuvok 2026-12-21; the interpreter survived it).
        /// </summary>
        [TestMethod(Timeout = 120000)]
        public async Task OrderedHostWrites_ManyQueued_InOrderAtShallowStack() => await RunTest(async accelerator =>
        {
            if (accelerator is not WasmAccelerator) throw new UnsupportedTestException("Wasm ordered host writes");
            const int writes = 2000, busy = 1 << 18;
            using var bx = accelerator.Allocate1D<float>(busy);
            using var by = accelerator.Allocate1D<float>(busy);
            using var slots = accelerator.Allocate1D<int>(writes);
            using var copy = accelerator.Allocate1D<int>(writes);
            bx.MemSetToZero(); slots.MemSetToZero();
            await accelerator.SynchronizeAsync();
            var k = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, ArrayView<float>>(OrderedOpsBusyKernel);
            bool probe = WasmAccelerator.OrderedOpStackProbe;
            try
            {
                WasmAccelerator.OrderedOpStackProbe = true; WasmAccelerator.OrderedOpMaxStackFrames = 0;
                k(accelerator.DefaultStream, busy, bx.View, by.View); // in flight while the writes are queued
                var one = new int[1];
                for (int i = 0; i < writes; i++) { one[0] = i * 3 + 1; slots.View.SubView(i, 1).CopyFromCPU(one); }
                slots.View.CopyTo(accelerator.DefaultStream, copy.View);
                await accelerator.SynchronizeAsync();
                var got = await copy.CopyToHostAsync();
                for (int i = 0; i < writes; i++) if (got[i] != i * 3 + 1) throw new Exception($"slot {i} = {got[i]}, expected {i * 3 + 1}");
                int depth = WasmAccelerator.OrderedOpMaxStackFrames;
                Console.WriteLine($"[report] ordered host writes: {writes} queued behind a dispatch, deepest stack {depth} frames");
                if (depth > 400) throw new Exception($"queued host writes ran {depth} frames deep: they complete as a chain of continuations (AOT overflows the stack)");
            }
            finally { WasmAccelerator.OrderedOpStackProbe = probe; }
        });
    }
}
