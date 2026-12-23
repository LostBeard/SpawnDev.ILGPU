using System;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Bytes and shorts at every offset in a 32-bit word, reached with a constant stride. The browser backends read the word and shift; on WebGL the
    // browser's shader compiler got the shift of `i * 6 + 3` wrong (found 2026-12-22 with an FP4 field at byte 3 of a 6-byte struct).
    public abstract partial class BackendTestBase
    {
        public struct ByteOffsets3 { public byte A, B, C; }
        public struct ByteOffsets5 { public byte A, B, C, D, E; }
        public struct ByteOffsets6 { public byte A, B, C, D, E, F; }
        public struct ByteOffsets7 { public byte A, B, C, D, E, F, G; }
        public struct ByteOffsetsShorts { public ushort A, B, C; }

        static void ByteOffsetsStructKernel(Index1D i, ArrayView<ByteOffsets3> s3, ArrayView<ByteOffsets5> s5, ArrayView<ByteOffsets6> s6, ArrayView<ByteOffsets7> s7, ArrayView<ByteOffsetsShorts> h,
            ArrayView<ulong> o, ArrayView<ulong> p)
        {
            var a = s3[i]; var b = s5[i]; var c = s6[i]; var d = s7[i]; var e = h[i];
            o[i] = ByteOffsetsJoin(a.A | (uint)a.B << 8 | (uint)a.C << 16 | (uint)b.A << 24, b.B | (uint)b.C << 8 | (uint)b.D << 16 | (uint)b.E << 24) * 31
                + ByteOffsetsJoin(c.A | (uint)c.B << 8 | (uint)c.C << 16 | (uint)c.D << 24, c.E | (uint)c.F << 8 | (uint)e.A << 16);
            p[i] = ByteOffsetsJoin(d.A | (uint)d.B << 8 | (uint)d.C << 16 | (uint)d.D << 24, d.E | (uint)d.F << 8 | (uint)d.G << 16) * 31 + (e.B | (uint)e.C << 16);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static ulong ByteOffsetsJoin(uint low, uint high) => low | (ulong)high << 32;

        /// <summary>Fields of structs whose size is no multiple of 4.</summary>
        [TestMethod]
        public async Task ByteOffsets_StructFields() => await RunTest(async accelerator =>
        {
            const int N = 256;
            static T[] Fill<T>(int seed) where T : unmanaged
            {
                var values = new T[N];
                var bytes = MemoryMarshal.AsBytes(values.AsSpan());
                for (int i = 0; i < bytes.Length; i++) bytes[i] = (byte)(i * 37 + i / 256 * 5 + seed);
                return values;
            }
            var v3 = Fill<ByteOffsets3>(1); var v5 = Fill<ByteOffsets5>(2); var v6 = Fill<ByteOffsets6>(3); var v7 = Fill<ByteOffsets7>(4); var vh = Fill<ByteOffsetsShorts>(5);
            using var s3 = accelerator.Allocate1D(v3);
            using var s5 = accelerator.Allocate1D(v5);
            using var s6 = accelerator.Allocate1D(v6);
            using var s7 = accelerator.Allocate1D(v7);
            using var h = accelerator.Allocate1D(vh);
            using var o = accelerator.Allocate1D<ulong>(N);
            using var p = accelerator.Allocate1D<ulong>(N);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ByteOffsets3>, ArrayView<ByteOffsets5>, ArrayView<ByteOffsets6>, ArrayView<ByteOffsets7>, ArrayView<ByteOffsetsShorts>, ArrayView<ulong>, ArrayView<ulong>>(
                ByteOffsetsStructKernel)(N, s3.View.BaseView, s5.View.BaseView, s6.View.BaseView, s7.View.BaseView, h.View.BaseView, o.View.BaseView, p.View.BaseView);
            var gotO = await o.CopyToHostAsync<ulong>();
            var gotP = await p.CopyToHostAsync<ulong>();
            for (int i = 0; i < N; i++)
            {
                var a = v3[i]; var b = v5[i]; var c = v6[i]; var d = v7[i]; var e = vh[i];
                ulong wantO = ByteOffsetsJoin(a.A | (uint)a.B << 8 | (uint)a.C << 16 | (uint)b.A << 24, b.B | (uint)b.C << 8 | (uint)b.D << 16 | (uint)b.E << 24) * 31
                    + ByteOffsetsJoin(c.A | (uint)c.B << 8 | (uint)c.C << 16 | (uint)c.D << 24, c.E | (uint)c.F << 8 | (uint)e.A << 16);
                ulong wantP = ByteOffsetsJoin(d.A | (uint)d.B << 8 | (uint)d.C << 16 | (uint)d.D << 24, d.E | (uint)d.F << 8 | (uint)d.G << 16) * 31 + (e.B | (uint)e.C << 16);
                if (gotO[i] != wantO || gotP[i] != wantP) throw new Exception($"on {BackendName}: element {i} = {gotO[i]:x} {gotP[i]:x}, expected {wantO:x} {wantP:x}");
            }
        });

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static uint ByteOffsetsFour(ArrayView<byte> v, int at) => v[at] | (uint)v[at + 1] << 8 | (uint)v[at + 2] << 16 | (uint)v[at + 3] << 24;

        static void ByteOffsetsViewKernel(Index1D i, ArrayView<byte> v, ArrayView<uint> by2, ArrayView<uint> by3, ArrayView<uint> by5, ArrayView<uint> by6, ArrayView<uint> by10)
        {
            by2[i] = ByteOffsetsFour(v, i * 2);
            by3[i] = ByteOffsetsFour(v, i * 3);
            by5[i] = ByteOffsetsFour(v, i * 5);
            by6[i] = ByteOffsetsFour(v, i * 6);
            by10[i] = ByteOffsetsFour(v, i * 10);
        }

        static void ByteOffsetsShortViewKernel(Index1D i, ArrayView<ushort> v, ArrayView<uint> by1, ArrayView<uint> by3, ArrayView<uint> by6)
        {
            by1[i] = v[i] | (uint)v[i + 1] << 16;
            by3[i] = v[i * 3] | (uint)v[i * 3 + 1] << 16;
            by6[i] = v[i * 6 + 1] | (uint)v[i * 6 + 3] << 16;
        }

        /// <summary>Interleaved data in byte and ushort views: four neighbours at i * 2, i * 3, i * 5, i * 6 and i * 10.</summary>
        [TestMethod]
        public async Task ByteOffsets_InterleavedViews() => await RunTest(async accelerator =>
        {
            const int N = 200;
            var bytes = Enumerable.Range(0, N * 10 + 4).Select(i => (byte)(i * 37 + i / 256 * 5 + 1)).ToArray();
            var shorts = Enumerable.Range(0, N * 6 + 4).Select(i => (ushort)(i * 4099 + 7)).ToArray();
            using var v = accelerator.Allocate1D(bytes);
            using var h = accelerator.Allocate1D(shorts);
            var o = Enumerable.Range(0, 5).Select(_ => accelerator.Allocate1D<uint>(N)).ToArray();
            try
            {
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<uint>, ArrayView<uint>, ArrayView<uint>, ArrayView<uint>, ArrayView<uint>>(ByteOffsetsViewKernel)(
                    N, v.View.BaseView, o[0].View.BaseView, o[1].View.BaseView, o[2].View.BaseView, o[3].View.BaseView, o[4].View.BaseView);
                int[] strides = { 2, 3, 5, 6, 10 };
                for (int k = 0; k < strides.Length; k++)
                {
                    var got = await o[k].CopyToHostAsync<uint>();
                    for (int i = 0; i < N; i++)
                        if (got[i] != BitConverter.ToUInt32(bytes, i * strides[k])) throw new Exception($"bytes at i * {strides[k]} on {BackendName}: element {i} = {got[i]:x8}, expected {BitConverter.ToUInt32(bytes, i * strides[k]):x8}");
                }
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ushort>, ArrayView<uint>, ArrayView<uint>, ArrayView<uint>>(ByteOffsetsShortViewKernel)(
                    N, h.View.BaseView, o[0].View.BaseView, o[1].View.BaseView, o[2].View.BaseView);
                (int Stride, int First, int Second)[] shapes = { (1, 0, 1), (3, 0, 1), (6, 1, 3) };
                for (int k = 0; k < shapes.Length; k++)
                {
                    var got = await o[k].CopyToHostAsync<uint>();
                    for (int i = 0; i < N; i++)
                    {
                        uint want = shorts[i * shapes[k].Stride + shapes[k].First] | (uint)shorts[i * shapes[k].Stride + shapes[k].Second] << 16;
                        if (got[i] != want) throw new Exception($"shorts at i * {shapes[k].Stride} on {BackendName}: element {i} = {got[i]:x8}, expected {want:x8}");
                    }
                }
            }
            finally { foreach (var buffer in o) buffer.Dispose(); }
        });
    }
}
