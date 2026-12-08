using System;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Geordi (Codecs VP8L, 2026-12-08): a [NoInlining] helper taking an ArrayView<long> (FastSLog2(tables, v)) was copied into every
    // call site on WebGPU (~100k characters each, one kernel 1.02M): the helper-function view ABI took 8/16/32-bit elements only,
    // so 64-bit views (two u32 words per element on WebGPU) kept the inlining path. Now long / ulong / double views qualify too.
    // Offsets at both levels: the kernel's view is a sub-view of a larger buffer (a non-zero binding offset) and the helper is
    // called with a sub-view of it (a non-zero helper element offset).
    public abstract partial class BackendTestBase
    {
        [MethodImpl(MethodImplOptions.NoInlining)]
        static long WideHelperLong(ArrayView<long> t, int v)
        {
            long s = 0;
            for (int i = 0; i < (v & 7) + 2; i++) s += t[(v + i) % (int)t.Length] * (i + 3);
            return s;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static double WideHelperDouble(ArrayView<double> t, int v)
        {
            double s = 0;
            for (int i = 0; i < (v & 7) + 2; i++) s += t[(v + i) % (int)t.Length] * (i + 0.5);
            return s;
        }

        static void WideHelperKernel(Index1D i, ArrayView<long> tl, ArrayView<double> td, ArrayView<long> ol, ArrayView<double> od)
        {
            int v = i * 7 + 1;
            ol[i] = WideHelperLong(tl, v) + WideHelperLong(tl.SubView(2, 10), v + 1) * 3;
            od[i] = WideHelperDouble(td, v) + WideHelperDouble(td.SubView(2, 10), v + 1) * 3;
        }

        static long WideHostLong(long[] t, int off, int len, int v)
        {
            long s = 0;
            for (int i = 0; i < (v & 7) + 2; i++) s += t[off + (v + i) % len] * (i + 3);
            return s;
        }

        static double WideHostDouble(double[] t, int off, int len, int v)
        {
            double s = 0;
            for (int i = 0; i < (v & 7) + 2; i++) s += t[off + (v + i) % len] * (i + 0.5);
            return s;
        }

        [TestMethod(Timeout = 120000)]
        public async Task WideViewHelper_LongAndDoubleViews_EmittedOnceAndMatchHost() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGPU)
            {
                var m = typeof(BackendTestBase).GetMethod(nameof(WideHelperKernel), System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!;
                var wgsl = ShaderCompiler.Generate(m, CapabilityProfiles.WebGPUBaseline).Source ?? "";
                foreach (var name in new[] { "fn WideHelperLong", "fn WideHelperDouble" })
                    if (!wgsl.Contains(name, StringComparison.Ordinal))
                        throw new Exception($"'{name}' was not emitted as a WGSL function: the 64-bit view helper was inlined at its call sites");
            }
            const int n = 517, tlen = 32, off = 3, vlen = 20;
            var tl = new long[tlen]; var td = new double[tlen];
            for (int k = 0; k < tlen; k++) { tl[k] = (long)k * 0x10000001L - 5; td[k] = k * 1.25 - 7.5; }
            using var dtl = accelerator.Allocate1D(tl); using var dtd = accelerator.Allocate1D(td);
            using var ol = accelerator.Allocate1D<long>(n); using var od = accelerator.Allocate1D<double>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<double>, ArrayView<long>, ArrayView<double>>(WideHelperKernel)(
                n, dtl.View.SubView(off, vlen), dtd.View.SubView(off, vlen), ol.View, od.View);
            var gl = await ol.CopyToHostAsync<long>(); var gd = await od.CopyToHostAsync<double>();
            for (int i = 0; i < n; i++)
            {
                int v = i * 7 + 1;
                long wl = WideHostLong(tl, off, vlen, v) + WideHostLong(tl, off + 2, 10, v + 1) * 3;
                double wd = WideHostDouble(td, off, vlen, v) + WideHostDouble(td, off + 2, 10, v + 1) * 3;
                if (gl[i] != wl) throw new Exception($"long o[{i}] = {gl[i]}, host {wl}");
                if (gd[i] != wd) throw new Exception($"double o[{i}] = {gd[i]}, host {wd}");
            }
        });
    }
}
