using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.SpawnJS;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.UnitTesting;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.ILGPU.WebGPU.Backend;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    public abstract partial class BackendTestBase
    {
        /// <summary>
        /// The batch's bind-group cache keys on the GPU OBJECTS, not their SpawnJS hold ids: the same buffer reaching a batch
        /// under a new hold id (a new .NET wrapper of it) must hit the bind group made for it. SD 1.5's steady UNet calls
        /// rebuilt 119-926 bind groups per call because one binding's buffer arrived under a new id every call (Lore's keys,
        /// 2026-12-11: only that id changed). Drives ilgpuWebGPUPlan.submitBatch directly with one dispatch record.
        /// </summary>
        [TestMethod(Timeout = 60000)]
        public async Task BindGroupCache_SameBufferUnderANewHoldId_Hits() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webgpu)
                throw new UnsupportedTestException("WebGPU-only (batch bind-group cache).");
            if (!WebGPUDispatchPlan.HelperLoaded)
                throw new UnsupportedTestException("the dispatch helper is not loaded");
            const string wgsl = "@group(0) @binding(0) var<storage, read_write> a : array<f32>;\n@compute @workgroup_size(1) fn main() { a[0] = a[0] + 1.0; }";
            var shader = webgpu.NativeAccelerator.GetOrCreateComputeShader(wgsl, "main", null, "bindgroup-identity");
            using var buf = accelerator.Allocate1D(new float[] { 5f, 0f, 0f, 0f });
            var gpu = ((WebGPUMemoryBuffer)buf.Buffer).NativeBuffer.NativeBuffer!;
            using var sameBufferNewHold = gpu.JSRefAs<GPUBuffer>();
            if (sameBufferNewHold.JSRef!.Id == gpu.JSRef!.Id) throw new Exception("the second wrapper did not get its own hold id");

            // the initial upload waits in the stream's batch: submit it first, or it lands after the hand-made batches below
            await accelerator.SynchronizeAsync();
            using var plan = SpawnJSRuntime.Instance.GlobalThis!.JSRef!.Get<SpawnJSObjectReference>("ilgpuWebGPUPlan");
            plan.CallVoid("setBindGroupReuse", true);
            var device = webgpu.NativeAccelerator.NativeDevice!;
            int Submit(GPUBuffer b)
            {
                var rec = new double[] { 0, shader.Pipeline!.JSRef!.Id, shader.BindGroupLayout!.JSRef!.Id, 1, 1, 1, 1, 0, b.JSRef!.Id, 0, 16 };
                using var r = new Float64Array(rec);
                using var data = new Uint8Array(0);
                return SpawnJSRuntime.Instance.Call<GPUDevice, Float64Array, int, Uint8Array, int, int, int, int, int, int, int>(
                    "ilgpuWebGPUPlan.submitBatch", device, r, rec.Length, data, 0, 0, 0, 0, 0, 0);
            }
            Submit(gpu);
            int missesAfterFirst = plan.Get<int>("bgMisses");
            Submit(sameBufferNewHold);
            int missesAfterSecond = plan.Get<int>("bgMisses");
            if (missesAfterSecond != missesAfterFirst)
                throw new Exception($"the same buffer under a new hold id missed the bind-group cache ({missesAfterSecond - missesAfterFirst} new bind groups)");
            var got = await buf.CopyToHostAsync<float>();
            if (got[0] != 7f) throw new Exception($"a[0] = {got[0]}, want 7 (two dispatches of +1)");
            Console.WriteLine("[ShaderExport] bind-group cache hit for the same buffer under a new hold id");
        });
    }
}
