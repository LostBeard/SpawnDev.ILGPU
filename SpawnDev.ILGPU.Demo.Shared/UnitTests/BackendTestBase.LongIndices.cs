using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Elements from 2^31 on. An index of type uint was widened to 64 bits and then folded to the signed 32-bit one: view[(long)2147483648u] was the element at -2147483648.
    public abstract partial class BackendTestBase
    {
        static void LongIndexKernel(Index1D i, ArrayView<sbyte> v, ArrayView<int> o, uint first)
        {
            uint u = first + (uint)i.X;
            o[i] = v[(long)u];
            v[(long)u + 64] = (sbyte)(v[(long)first + i.X] + 1);
        }

        [TestMethod]
        public async Task LongBuffer_UnsignedIndex() => await RunTest(async accelerator =>
        {
            const long first = 1L << 31, length = first + 128; const int n = 32;
            if (accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL or AcceleratorType.Wasm) throw new UnsupportedTestException("no buffers of 2 GiB in a browser");
            if (accelerator.MemorySize < 2 * length) throw new UnsupportedTestException("needs a buffer of 2 GiB");
            MemoryBuffer1D<sbyte, Stride1D.Dense> v;
            try { v = accelerator.Allocate1D<sbyte>(length); }
            catch (Exception e) { throw new UnsupportedTestException($"no buffer of 2 GiB: {e.Message}"); }
            using (v)
            {
                var data = new sbyte[128]; for (int i = 0; i < data.Length; i++) data[i] = (sbyte)(i - 50);
                v.View.SubView(first, data.Length).CopyFromCPU(data);
                using var o = accelerator.Allocate1D<int>(n);
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<sbyte>, ArrayView<int>, uint>(LongIndexKernel)(n, v.View, o.View, (uint)first);
                await accelerator.SynchronizeAsync();
                var got = await o.CopyToHostAsync<int>(); var after = new sbyte[data.Length]; v.View.SubView(first, data.Length).CopyToCPU(after);
                for (int i = 0; i < data.Length; i++)
                {
                    if (i < n && got[i] != data[i]) throw new Exception($"element {first + i} read as {got[i]}, expected {data[i]}");
                    int want = i is >= 64 and < 64 + n ? data[i - 64] + 1 : data[i];
                    if (after[i] != want) throw new Exception($"element {first + i} is {after[i]} afterwards, expected {want}");
                }
            }
        });
    }
}
