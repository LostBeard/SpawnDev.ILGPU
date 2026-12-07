using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // ArrayView<T>.CopyToHostAsync(T[] destination, long destinationOffset) (5.4.66). Tuvok (SpawnDev.ILGPU.ML LtxVae tiled
    // decode): each chunk's three channel planes were read into new arrays and Array.Copy'd into the clip array, one extra host
    // copy per plane. The overload reads each view straight into the caller's array at an offset.
    public abstract partial class BackendTestBase
    {
        static void ArrayViewCopyToHostDestinationFillKernel(Index1D i, ArrayView<float> data) => data[i] = i * 0.5f + 1f;

        /// <summary>
        /// Three channel planes of 262,144 floats (a 512x512 frame), read from views at non-zero offsets of one device buffer into
        /// one host array at three offsets: every element lands where it belongs and the sentinels around them stay untouched.
        /// </summary>
        [TestMethod(Timeout = 120000)]
        public async Task ArrayViewCopyToHost_IntoDestinationAtOffset_ChannelPlanes() => await RunTest(async accelerator =>
        {
            const int plane = 512 * 512;
            const int lead = 3;            // the planes start 3 floats into the device buffer: a non-zero source offset
            int n = lead + 3 * plane;
            using var device = accelerator.Allocate1D<float>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>>(ArrayViewCopyToHostDestinationFillKernel)(n, device.View);

            const float sentinel = -7f;
            const int gap = 5;             // destination: [gap sentinels][plane][gap][plane][gap][plane][gap]
            var host = new float[3 * plane + 4 * gap];
            Array.Fill(host, sentinel);
            for (int c = 0; c < 3; c++)
                await device.View.SubView(lead + c * plane, plane).CopyToHostAsync(host, gap + c * (plane + gap));

            for (int c = 0; c < 3; c++)
            {
                int dst = gap + c * (plane + gap);
                for (int k = 0; k < plane; k++)
                {
                    float want = (lead + c * plane + k) * 0.5f + 1f;
                    if (host[dst + k] != want)
                        throw new Exception($"plane {c} element {k}: {host[dst + k]}, expected {want}");
                }
                for (int g = 0; g < gap; g++)
                    if (host[dst - gap + g] != sentinel)
                        throw new Exception($"destination element {dst - gap + g} before plane {c} was overwritten ({host[dst - gap + g]})");
            }
            for (int g = host.Length - gap; g < host.Length; g++)
                if (host[g] != sentinel) throw new Exception($"destination element {g} after the last plane was overwritten ({host[g]})");

            // A view that does not fit the destination at that offset is refused before anything is read.
            bool threw = false;
            try { await device.View.SubView(lead, plane).CopyToHostAsync(host, host.Length - plane + 1); }
            catch (ArgumentOutOfRangeException) { threw = true; }
            if (!threw) throw new Exception("a view that overruns the destination did not throw");
        });
    }
}
