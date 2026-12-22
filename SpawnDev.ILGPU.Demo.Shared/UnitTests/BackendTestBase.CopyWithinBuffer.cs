using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    public abstract partial class BackendTestBase
    {
        /// <summary>
        /// ArrayView.CopyTo between two SubViews of ONE buffer: apart, overlapping either way, at unaligned offsets. WebGPU threw ("Source and
        /// destination are the same buffer": copyBufferToBuffer forbids it; SpawnDev.Codecs' VP8 encoder, Geordi 2026-12-21). Each case is checked
        /// against the same copy on the host, as a memmove (the source as it was before the copy).
        /// </summary>
        [TestMethod]
        public async Task CopyTo_SubViewsOfOneBuffer_LikeMemmove() => await RunTest(async accelerator =>
        {
            const int length = 6568;
            var cases = new (int From, int To, int Count)[]
            {
                (964, 3400, 1056),  // apart (Geordi's case)
                (0, 4096, 2048),    // apart, aligned
                (100, 612, 1000),   // overlapping, forward
                (900, 400, 1000),   // overlapping, backward
                (3, 5001, 777),     // apart, unaligned both
                (2, 3, 500),        // overlapping by all but one byte, unaligned
            };
            var host = new byte[length];
            for (int i = 0; i < length; i++) host[i] = (byte)(i * 31 + 7);
            using var buffer = accelerator.Allocate1D(host);
            foreach (var (from, to, count) in cases)
            {
                buffer.View.SubView(from, count).CopyTo(buffer.View.SubView(to, count));
                var moved = new byte[count];
                Array.Copy(host, from, moved, 0, count);
                Array.Copy(moved, 0, host, to, count);
                var got = await buffer.CopyToHostAsync();
                for (int i = 0; i < length; i++)
                    if (got[i] != host[i]) throw new Exception($"copy {count} bytes {from} -> {to}: byte {i} = {got[i]}, expected {host[i]}");
            }
        });

        /// <summary>
        /// The same with 2 MB: a copy done in blocks or by several engines at once shows an overlap it does not handle only when it is large.
        /// </summary>
        [TestMethod]
        public async Task CopyTo_LargeOverlappingRanges_LikeMemmove() => await RunTest(async accelerator =>
        {
            const int length = 1 << 21;
            var host = new byte[length];
            for (int i = 0; i < length; i++) host[i] = (byte)(i * 31 + (i >> 8) * 17 + (i >> 16));
            using var buffer = accelerator.Allocate1D(host);
            foreach (var (from, to) in new[] { (0, 4096), (4096, 0), (0, 4), (4, 0), (0, 1), (1, 0), (0, 1000003), (65536, 4096) })
            {
                int count = length - Math.Max(from, to);
                buffer.View.SubView(from, count).CopyTo(buffer.View.SubView(to, count));
                Buffer.BlockCopy(host, from, host, to, count); // a memmove
                var got = await buffer.CopyToHostAsync();
                if (!got.AsSpan().SequenceEqual(host))
                {
                    int i = 0;
                    while (got[i] == host[i]) i++;
                    throw new Exception($"copy {from} -> {to} ({count} bytes) on {BackendName}: byte {i} = {got[i]}, expected {host[i]}");
                }
            }
        });
    }
}
