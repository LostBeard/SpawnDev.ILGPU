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

        /// <summary>
        /// A buffer that is destroyed takes its bind groups out of the batch's cache, the groups of other buffers stay. WebKit keeps
        /// the memory of a destroyed buffer while a bind group refers to it, so a run that destroys buffers grew until Safari ended
        /// the page (SD-Turbo, Safari 26.4, 2026-12-30). Also when the destroy has to wait behind queued work, and for groups
        /// that went to an older generation of the cache.
        /// </summary>
        [TestMethod(Timeout = 60000)]
        public async Task BindGroupCache_ADestroyedBuffer_TakesItsGroupsAlong() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webgpu)
                throw new UnsupportedTestException("WebGPU-only (batch bind-group cache).");
            if (!WebGPUDispatchPlan.HelperLoaded)
                throw new UnsupportedTestException("the dispatch helper is not loaded");
            const string wgsl = "@group(0) @binding(0) var<storage, read_write> a : array<f32>;\n@group(0) @binding(1) var<storage, read_write> b : array<f32>;\n"
                + "@compute @workgroup_size(1) fn main() { a[0] = a[0] + b[0]; }";
            var shader = webgpu.NativeAccelerator.GetOrCreateComputeShader(wgsl, "main", null, "bindgroup-destroyed");
            GPUBuffer Gpu(MemoryBuffer1D<float, Stride1D.Dense> b) => ((WebGPUMemoryBuffer)b.Buffer).NativeBuffer.NativeBuffer!;
            using var sum = accelerator.Allocate1D(new float[] { 0f, 0f, 0f, 0f });
            using var stays = accelerator.Allocate1D(new float[] { 1f, 0f, 0f, 0f });
            var goes = accelerator.Allocate1D(new float[] { 10f, 0f, 0f, 0f });
            var goesLater = accelerator.Allocate1D(new float[] { 100f, 0f, 0f, 0f });
            var goesOld = accelerator.Allocate1D(new float[] { 1000f, 0f, 0f, 0f });
            var goesOlder = accelerator.Allocate1D(new float[] { 100000f, 0f, 0f, 0f });
            using var other = accelerator.Allocate1D(new float[] { 10000f, 0f, 0f, 0f });
            await accelerator.SynchronizeAsync();
            using var plan = SpawnJSRuntime.Instance.GlobalThis!.JSRef!.Get<SpawnJSObjectReference>("ilgpuWebGPUPlan");
            plan.CallVoid("setBindGroupReuse", false);   // an empty cache
            plan.CallVoid("setBindGroupReuse", true);
            var device = webgpu.NativeAccelerator.NativeDevice!;
            void Submit(MemoryBuffer1D<float, Stride1D.Dense> b)
            {
                var rec = new double[] { 0, shader.Pipeline!.JSRef!.Id, shader.BindGroupLayout!.JSRef!.Id, 2, 1, 1, 1, 0, Gpu(sum).JSRef!.Id, 0, 16, 1, Gpu(b).JSRef!.Id, 0, 16 };
                using var r = new Float64Array(rec);
                using var data = new Uint8Array(0);
                SpawnJSRuntime.Instance.Call<GPUDevice, Float64Array, int, Uint8Array, int, int, int, int, int, int, int>(
                    "ilgpuWebGPUPlan.submitBatch", device, r, rec.Length, data, 0, 0, 0, 0, 0, 0);
            }
            int Groups(MemoryBuffer1D<float, Stride1D.Dense> b) => plan.Call<GPUBuffer, int>("cachedGroupsOf", Gpu(b));
            int All() => plan.Call<GPUDevice, int>("cachedGroups", device);
            void Expect(int got, int want, string what) { if (got != want) throw new Exception($"{what}: {got} cached bind groups, want {want}"); }
            int generation = plan.Get<int>("bgGenMax");
            try
            {
                Submit(stays); Submit(goes);
                Expect(Groups(sum), 2, "two launches"); Expect(Groups(goes), 1, "the buffer before it goes");
                goes.Dispose();
                Expect(Groups(sum), 1, "after one buffer was destroyed"); Expect(Groups(stays), 1, "the buffer that stays");
                int misses = plan.Get<int>("bgMisses");
                Submit(stays);
                Expect(plan.Get<int>("bgMisses") - misses, 0, "made again for the buffer that stays");

                // behind queued work: the batch and the destroy both wait, and the batch puts the group into the cache first
                plan.CallVoid("hookQueue", device);
                using (var nothing = Callback.Create(() => { }))
                {
                    plan.CallVoid("enqueue", device, (object?)null, nothing);
                    int waited = plan.Get<int>("destroysDeferred");
                    Submit(goesLater);
                    goesLater.Dispose();
                    if (plan.Get<int>("destroysDeferred") != waited + 1) throw new Exception("the destroy did not wait: this part tests nothing");
                    await accelerator.SynchronizeAsync();
                    for (int i = 0; i < 100 && plan.Get<int>("destroysDeferredDone") != plan.Get<int>("destroysDeferred"); i++) await Task.Delay(10);
                    Expect(Groups(sum), 1, "after a destroy that waited");
                }

                // older generations: what nobody used goes, and a buffer that is destroyed then is found in the older one, too
                plan.Set("bgGenMax", 0);
                Submit(goesOld);   // begins a generation; the group of `stays` is in the one before
                Expect(Groups(sum), 2, "one group in each generation");
                goesOld.Dispose();
                Expect(Groups(sum), 1, "after a buffer of the new generation was destroyed"); Expect(All(), 1, "all, after that");
                Submit(stays); Submit(stays);
                Expect(Groups(sum), 1, "the group that is used goes along"); Expect(Groups(stays), 1, "the group that is used goes along, for its buffer");
                Submit(goesOlder); Submit(other);   // the group of goesOlder is in the generation before
                goesOlder.Dispose();
                Expect(All(), 1, "all, after a buffer of the older generation was destroyed");
                Submit(stays); Submit(other); Submit(other);   // two generations without `stays`
                Expect(Groups(stays), 0, "a group nobody used for two generations"); Expect(Groups(sum), 1, "the buffer that lives on does not keep it"); Expect(All(), 1, "all, at the end");
            }
            finally { plan.Set("bgGenMax", generation); goes.Dispose(); goesLater.Dispose(); goesOld.Dispose(); goesOlder.Dispose(); }
            var got = await sum.CopyToHostAsync<float>();
            if (got[0] != 131115f) throw new Exception($"the sum is {got[0]}, want 131115 (1 + 10 + 1 + 100 + 1000 + 1 + 1 + 100000 + 10000 + 1 + 2 * 10000)");
        });
    }
}
