using System;
using System.Diagnostics;
using System.Linq;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.SpawnJS;
using SpawnDev.UnitTesting;
using SpawnDev.ILGPU.WebGPU;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Firefox before 164 looks for finished GPU work every 100 ms, and at every submit (Mozilla bug 1870699, measured by Lore).
    public abstract partial class BackendTestBase
    {
        static void HurriedWaitKernel(Index1D i, ArrayView<int> data) => data[i] = data[i] * 3 + 1;

        static int HurriedWaitCounter(string name)
        {
            using var plan = SpawnJSRuntime.Instance.GlobalThis!.JSRef!.Get<SpawnJSObjectReference>("ilgpuWebGPUPlan");
            return plan.Get<int>(name);
        }

        /// <summary>
        /// With the helper on, in every browser: the results are right, whether one waits or several at once, and the empty
        /// submits end with the last wait. As this browser needs it: reading back 80 bytes takes nowhere near 100 ms.
        /// </summary>
        [TestMethod(Timeout = 60000)]
        public async Task HurriedWaits_ReadBacksAreRightAndQuick() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webgpu) throw new UnsupportedTestException("WebGPU only (waits of the browser).");
            var device = webgpu.NativeAccelerator.NativeDevice!;
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(HurriedWaitKernel);
            const int n = 20;
            async Task ReadBacksAsync(string what)
            {
                using var a = accelerator.Allocate1D(Enumerable.Range(0, n).ToArray());
                using var b = accelerator.Allocate1D(Enumerable.Range(100, n).ToArray());
                kernel(n, a.View);
                kernel(n, b.View);
                var both = await Task.WhenAll(a.CopyToHostAsync<int>(), b.CopyToHostAsync<int>());
                await accelerator.SynchronizeAsync();
                for (int i = 0; i < n; i++)
                    if (both[0][i] != i * 3 + 1 || both[1][i] != (i + 100) * 3 + 1)
                        throw new Exception($"{what}: element {i} is {both[0][i]} and {both[1][i]}");
            }
            try
            {
                if (!WebGPUDispatchPlan.HurryWaits(device, 1)) throw new Exception("the helper script has no hurryWaits");
                for (int k = 0; k < 10; k++) await ReadBacksAsync("with empty submits");
                await Task.Delay(50);
                int waiting = HurriedWaitCounter("_hurryWaits"), submits = HurriedWaitCounter("hurrySubmits");
                await Task.Delay(100);
                if (waiting != 0 || HurriedWaitCounter("hurrySubmits") != submits)
                    throw new Exception($"nobody waits any more, but {waiting} waits are counted and {HurriedWaitCounter("hurrySubmits") - submits} more submits came");

                WebGPUDispatchPlan.HurryWaits(device, 2);
                await ReadBacksAsync("switched off");
                if (HurriedWaitCounter("hurrySubmits") != submits) throw new Exception("switched off, but it still submits");
            }
            finally { WebGPUDispatchPlan.HurryWaits(device); }

            using var data = accelerator.Allocate1D<int>(n);
            var times = new double[12];
            for (int k = 0; k < times.Length; k++)
            {
                kernel(n, data.View);
                var watch = Stopwatch.StartNew();
                await data.CopyToHostAsync<int>();
                times[k] = watch.Elapsed.TotalMilliseconds;
            }
            Array.Sort(times);
            Console.WriteLine($"[report] read-back of 80 bytes: median {times[6]:F1} ms ({times[0]:F1} to {times[^1]:F1})");
            if (times[6] > 60) throw new Exception($"a read-back of 80 bytes takes {times[6]:F1} ms");
        });
    }
}
