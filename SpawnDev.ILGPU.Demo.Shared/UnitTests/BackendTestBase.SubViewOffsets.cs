using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.ILGPU.WebGPU.Backend;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    public abstract partial class BackendTestBase
    {
        // Views of views read in a loop, over buffers that are passed from an element on that is not their first: buffer offset, both views' offsets and the index have to add up. On WebGPU what does not change in the
        // loop is added first, so that the shader compiler can take the sum out of the loop (1,942 -> 1,792 us for an attention kernel in Chrome, 2027-01-01).
        static void SubViewsInALoopKernel(Index1D i, ArrayView<int> x, ArrayView<float> y, ArrayView<int> o, int length)
        {
            var a = x.SubView(i * 3 + 1, length + 2); var b = a.SubView(2, length); var c = y.SubView(i, length); int s = 0;
            for (int k = 0; k < length; k++) s += b[k] * (k + 1) + (int)c[k];
            o[i] = s;
        }

        [TestMethod]
        public async Task SubViews_ReadInALoop_OverViewsWithAnOffset() => await RunTest(async accelerator =>
        {
            const int n = 200, length = 37, xFrom = 67, yFrom = 131, oFrom = 5; string? wgsl = null;
            var xs = Enumerable.Range(0, xFrom + 3 * n + length + 8).Select(k => k * 7919 % 1000 - 500).ToArray(); var ys = Enumerable.Range(0, yFrom + n + length).Select(k => (float)(k * 31 % 200 - 100)).ToArray();
            using var xb = accelerator.Allocate1D(xs); using var yb = accelerator.Allocate1D(ys); using var ob = accelerator.Allocate1D(Enumerable.Repeat(-7, n + 2 * oFrom).ToArray());
            Action<string, string, WGSLEntry> handler = (name, source, info) => { if (name.Contains(nameof(SubViewsInALoopKernel), StringComparison.Ordinal)) wgsl = source; };
            bool cache = SpawnDev.ILGPU.ShaderArtifactCache.Enabled; accelerator.ClearCache(ClearCacheMode.Everything); SpawnDev.ILGPU.ShaderArtifactCache.Enabled = false; WebGPUBackend.OnShaderCompiled += handler;
            try
            {
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, int>(SubViewsInALoopKernel)(n, xb.View.SubView(xFrom, xs.Length - xFrom), yb.View.SubView(yFrom, ys.Length - yFrom), ob.View.SubView(oFrom, n), length);
                await accelerator.SynchronizeAsync();
            }
            finally { WebGPUBackend.OnShaderCompiled -= handler; SpawnDev.ILGPU.ShaderArtifactCache.Enabled = cache; }
            var got = await ob.CopyToHostAsync<int>();
            for (int i = -oFrom; i < n + oFrom; i++)
            {
                int want = -7; if (i >= 0 && i < n) { want = 0; for (int k = 0; k < length; k++) want += xs[xFrom + i * 3 + 3 + k] * (k + 1) + (int)ys[yFrom + i + k]; }
                if (got[oFrom + i] != want) throw new Exception($"{BackendName}, output {i}: {got[oFrom + i]}, expected {want}");
            }
            // ((i32(_sp_3) + ((v_1) + (v_2))) + (v_9)): the offsets in a bracket of their own
            if (accelerator is WebGPUAccelerator && !System.Text.RegularExpressions.Regex.IsMatch(wgsl ?? "", @"\(\(i32\(_sp_\d+\) \+ \(\(\w+\) \+ \(\w+\)\)\) \+ \(\w+\)\)")) throw new Exception("WebGPU: the offsets of the views are not added up before the index");
        });
    }
}
