using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // 5.4.66 (Geordi, Codecs WebP): on WebGPU a sub-word view (byte, short, bf16, FP8, ...) is packed into u32 words.
    //  - A view the kernel never writes is now a plain array<u32> read with plain loads for EVERY sub-word type (was Float16 only;
    //    a never-written byte view paid an atomicLoad per word).
    //  - A written view whose parameter carries [ExclusiveWordWrites] is a plain array<u32> too: its stores are a plain
    //    load/mask/store of the word (no atomicOr + atomicAnd) and its loads plain. Latency-bound byte scratch ran 1.7-1.9x slower
    //    than int scratch with the atomics (BackendTestBase.SubWordScratchCost).
    public abstract partial class BackendTestBase
    {
        static void PlainSubWordReadOnlyKernel(Index1D i, ArrayView<byte> u8, ArrayView<sbyte> s8, ArrayView<short> s16,
            ArrayView<ushort> u16, ArrayView<BFloat16> bf, ArrayView<Float8E4M3> f8, ArrayView<float> o)
        {
            o[i] = u8[i] + s8[i] * 3 + s16[i] * 7 + u16[i] * 11 + (float)bf[i] * 13f + (float)f8[i] * 17f;
        }

        // Each thread owns a 16-byte (4-word) region of the scratch: no two threads write one word.
        static void PlainSubWordExclusiveKernel(Index1D t, [ExclusiveWordWrites] ArrayView<byte> s, ArrayView<int> o)
        {
            int b = t * 16;
            int acc = 0;
            for (int r = 0; r < 4; r++)
                for (int j = 0; j < 16; j++)
                {
                    int v = s[b + ((j * 5 + r) & 15)];
                    s[b + j] = (byte)(v + j + r);
                    acc += v;
                }
            o[t] = acc;
        }

        // The same kernel without the attribute: stays atomic (the reference, and the structural contrast).
        static void PlainSubWordAtomicTwinKernel(Index1D t, ArrayView<byte> s, ArrayView<int> o)
        {
            int b = t * 16;
            int acc = 0;
            for (int r = 0; r < 4; r++)
                for (int j = 0; j < 16; j++)
                {
                    int v = s[b + ((j * 5 + r) & 15)];
                    s[b + j] = (byte)(v + j + r);
                    acc += v;
                }
            o[t] = acc;
        }

        // Through view helpers emitted as functions (Geordi: Intra4Preds kept 3 WebP stages atomic): the helpers address the
        // kernel's binding directly, so the opt-in and the read-only demotion must reach their bodies too.
        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
        static void PlainSubWordHelperWrite(ArrayView<byte> s, int b, int v)
        {
            for (int k = 0; k < 4; k++) s[b + k] = (byte)(v + k * 3);
        }

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
        static int PlainSubWordHelperSum(ArrayView<byte> src, int b)
        {
            int sum = 0;
            for (int k = 0; k < 4; k++) sum += src[b + k];
            return sum;
        }

        static void PlainSubWordThroughHelpersKernel(Index1D t, [ExclusiveWordWrites] ArrayView<byte> s, ArrayView<byte> src, ArrayView<int> o)
        {
            int b = t * 4;
            PlainSubWordHelperWrite(s, b, PlainSubWordHelperSum(src, b));
            o[t] = s[b] + s[b + 1] * 256 + s[b + 2] * 65536 + s[b + 3] * 16777216;
        }

        static string PlainSubWordWgsl(string kernel)
        {
            var m = typeof(BackendTestBase).GetMethod(kernel, System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!;
            return ShaderCompiler.Generate(m, CapabilityProfiles.WebGPUBaseline).Source ?? "";
        }

        [TestMethod(Timeout = 120000)]
        public async Task PlainSubWord_ReadOnlyViews_PlainLoadsAndMatchHost() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGPU)
            {
                var wgsl = PlainSubWordWgsl(nameof(PlainSubWordReadOnlyKernel));
                if (wgsl.Contains("atomic<u32>", StringComparison.Ordinal) || wgsl.Contains("atomicLoad(&param", StringComparison.Ordinal))
                    throw new Exception("a never-written sub-word view is still atomic<u32> / atomicLoad in the WGSL");
            }
            const int n = 1031;   // not a multiple of 4: the last word is partial
            var u8 = new byte[n]; var s8 = new sbyte[n]; var s16 = new short[n]; var u16 = new ushort[n];
            var bf = new BFloat16[n]; var f8 = new Float8E4M3[n];
            for (int i = 0; i < n; i++)
            {
                u8[i] = (byte)(i * 7); s8[i] = (sbyte)(i * 5 - 300); s16[i] = (short)(i * 61 - 30000); u16[i] = (ushort)(i * 59);
                bf[i] = (BFloat16)((i % 37) * 0.25f - 4f); f8[i] = (Float8E4M3)((i % 23) * 0.5f - 5f);
            }
            using var du8 = accelerator.Allocate1D(u8); using var ds8 = accelerator.Allocate1D(s8);
            using var ds16 = accelerator.Allocate1D(s16); using var du16 = accelerator.Allocate1D(u16);
            using var dbf = accelerator.Allocate1D(bf); using var df8 = accelerator.Allocate1D(f8);
            using var dout = accelerator.Allocate1D<float>(n);
            var k = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<sbyte>, ArrayView<short>, ArrayView<ushort>,
                ArrayView<BFloat16>, ArrayView<Float8E4M3>, ArrayView<float>>(PlainSubWordReadOnlyKernel);
            k(n, du8.View, ds8.View, ds16.View, du16.View, dbf.View, df8.View, dout.View);
            var got = await dout.CopyToHostAsync<float>();
            for (int i = 0; i < n; i++)
            {
                float want = u8[i] + s8[i] * 3 + s16[i] * 7 + u16[i] * 11 + (float)bf[i] * 13f + (float)f8[i] * 17f;
                if (got[i] != want) throw new Exception($"o[{i}] = {got[i]}, host {want}");
            }
        });

        [TestMethod(Timeout = 120000)]
        public async Task PlainSubWord_ExclusiveWordWrites_PlainStoresAndMatchAtomicTwin() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGPU)
            {
                var plain = PlainSubWordWgsl(nameof(PlainSubWordExclusiveKernel));
                var twin = PlainSubWordWgsl(nameof(PlainSubWordAtomicTwinKernel));
                if (plain.Contains("atomic<u32>", StringComparison.Ordinal) || plain.Contains("atomicOr", StringComparison.Ordinal)
                    || plain.Contains("atomicLoad(&param", StringComparison.Ordinal))
                    throw new Exception("[ExclusiveWordWrites] byte view is still atomic in the WGSL (atomic<u32> / atomicOr / atomicLoad)");
                if (!twin.Contains("atomic<u32>", StringComparison.Ordinal) || !twin.Contains("atomicOr", StringComparison.Ordinal))
                    throw new Exception("the byte view WITHOUT the attribute is no longer atomic: writes from neighbouring threads would race");
            }
            const int threads = 4099;
            var init = new byte[threads * 16];
            for (int i = 0; i < init.Length; i++) init[i] = (byte)(i * 29 + 3);
            using var sa = accelerator.Allocate1D(init);
            using var sb = accelerator.Allocate1D(init);
            using var oa = accelerator.Allocate1D<int>(threads);
            using var ob = accelerator.Allocate1D<int>(threads);
            var ke = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>>(PlainSubWordExclusiveKernel);
            var kt = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>>(PlainSubWordAtomicTwinKernel);
            ke(threads, sa.View, oa.View);
            kt(threads, sb.View, ob.View);
            var ga = await oa.CopyToHostAsync<int>(); var gb = await ob.CopyToHostAsync<int>();
            var sca = await sa.CopyToHostAsync<byte>(); var scb = await sb.CopyToHostAsync<byte>();
            for (int t = 0; t < threads; t++)
                if (ga[t] != gb[t]) throw new Exception($"thread {t}: exclusive {ga[t]}, atomic twin {gb[t]}");
            for (int i = 0; i < sca.Length; i++)
                if (sca[i] != scb[i]) throw new Exception($"scratch byte {i}: exclusive {sca[i]}, atomic twin {scb[i]}");
        });
        [TestMethod(Timeout = 120000)]
        public async Task PlainSubWord_ThroughViewHelperFunctions_PlainAndMatchHost() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGPU)
            {
                var wgsl = PlainSubWordWgsl(nameof(PlainSubWordThroughHelpersKernel));
                if (!wgsl.Contains("fn PlainSubWordHelperWrite", StringComparison.Ordinal) || !wgsl.Contains("fn PlainSubWordHelperSum", StringComparison.Ordinal))
                    throw new Exception("the helpers were not emitted as WGSL functions: the test no longer covers its shape");
                if (wgsl.Contains("atomic", StringComparison.Ordinal))
                    throw new Exception("a sub-word view used through a view-helper function is still atomic (the [ExclusiveWordWrites] scratch or the read-only source)");
            }
            const int threads = 2053;
            var src = new byte[threads * 4];
            for (int i = 0; i < src.Length; i++) src[i] = (byte)(i * 11 + 1);
            using var ds = accelerator.Allocate1D<byte>(threads * 4);
            using var dsrc = accelerator.Allocate1D(src);
            using var o = accelerator.Allocate1D<int>(threads);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>>(PlainSubWordThroughHelpersKernel)(threads, ds.View, dsrc.View, o.View);
            var got = await o.CopyToHostAsync<int>();
            for (int t = 0; t < threads; t++)
            {
                int sum = src[t * 4] + src[t * 4 + 1] + src[t * 4 + 2] + src[t * 4 + 3];
                int want = 0;
                for (int k = 0; k < 4; k++) want += (byte)(sum + k * 3) << (8 * k);
                if (got[t] != want) throw new Exception($"thread {t}: {got[t]}, host {want}");
            }
        });
    }
}
