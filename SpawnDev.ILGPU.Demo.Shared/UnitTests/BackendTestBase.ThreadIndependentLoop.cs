using System;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.CodeGen;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.ILGPU.WebGPU.Backend;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    public abstract partial class BackendTestBase
    {
        // Apple's Metal compiler doubled s1 from the second iteration on (plain WGSL and WebGL, M4 and M6, 2026-12-16): the loop
        // depends only on constants and buffer contents, and s0 is added to once more after it. The count comes from a buffer
        // so that no compiler unrolls the loop. On WebGPU an implicitly grouped kernel is right even unguarded: its exit for surplus
        // threads comes first, so the loop depends on the thread. An EXPLICITLY grouped kernel has no such exit and was wrong.
        static void ThreadIndependentLongSumsKernel(Index1D i, ArrayView<int> count, ArrayView<long> result)
        {
            long c = 0, s0 = 0, s1 = 0;
            int n = count[0];
            for (int k = 0; k < n; k++) { s0 += c; s1 += c; c += 16; }
            s0 += c;
            result[i * 2] = s0;
            result[i * 2 + 1] = s1;
        }

        static void ThreadIndependentLongSumsGroupedKernel(ArrayView<int> count, ArrayView<long> result)
        {
            long c = 0, s0 = 0, s1 = 0;
            int n = count[0];
            for (int k = 0; k < n; k++) { s0 += c; s1 += c; c += 16; }
            s0 += c;
            int i = Grid.GlobalIndex.X;
            result[i * 2] = s0;
            result[i * 2 + 1] = s1;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static long ThreadIndependentLongSumsHelper(int n, long step)
        {
            long c = 0, s0 = 0, s1 = 0;
            for (int k = 0; k < n; k++) { s0 += c; s1 += c; c += step; }
            s0 += c;
            return s0 * 1000003L + s1;
        }

        static void ThreadIndependentLongSumsHelperKernel(Index1D i, ArrayView<int> count, ArrayView<long> result)
        {
            result[i * 2] = ThreadIndependentLongSumsHelper(count[0], 16);
            result[i * 2 + 1] = i;
        }

        // A helper that takes a view is written by the kernel generator as a function of its own: main's builtins are not in scope there
        // (5.4.80-local.2 named group_id in it, and 27 SpawnDev.Codecs tests failed to load on a Mac; found by Geordi).
        [MethodImpl(MethodImplOptions.NoInlining)]
        static long ThreadIndependentLongSumsViewHelper(ArrayView<int> count, long step)
        {
            long c = 0, s0 = 0, s1 = 0;
            int n = count[0];
            for (int k = 0; k < n; k++) { s0 += c; s1 += c; c += step; }
            s0 += c;
            return s0 * 1000003L + s1;
        }

        static void ThreadIndependentLongSumsViewHelperKernel(Index1D i, ArrayView<int> count, ArrayView<long> result)
        {
            result[i * 2] = ThreadIndependentLongSumsViewHelper(count, 16);
            result[i * 2 + 1] = i;
        }

        // Helpers that synchronize threads inside a loop carrying 64-bit values, one plain and one with a view: WGSL allows a barrier
        // only where every thread arrives, and its analysis counts the helpers' guard as different per thread.
        [MethodImpl(MethodImplOptions.NoInlining)]
        static long LongSumBarrierHelper(int n, long step)
        {
            long c = 0, s0 = 0;
            for (int k = 0; k < n; k++) { s0 += c; c += step; Group.Barrier(); }
            return s0 + c;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static void LongSumBarrierViewHelper(ArrayView<long> result, int at, int n, long step)
        {
            long c = 0, s0 = 0;
            for (int k = 0; k < n; k++) { s0 += c; c += step; Group.Barrier(); }
            result[at] = s0 + c;
        }

        static void LongSumBarrierHelpersKernel(ArrayView<long> result, int n)
        {
            int i = Grid.GlobalIndex.X;
            result[i * 2] = LongSumBarrierHelper(n, 16);
            LongSumBarrierViewHelper(result, i * 2 + 1, n, 16);
        }

        static async Task LongSumBarrierHelpersRun(Accelerator accelerator, string what)
        {
            const int threads = 4, n = 50;
            long expected = 8L * n * (n - 1) + 16L * n;
            using var r = accelerator.Allocate1D<long>(threads * 2);
            accelerator.LoadStreamKernel<ArrayView<long>, int>(LongSumBarrierHelpersKernel)(new KernelConfig(1, threads), r.View, n);
            await accelerator.SynchronizeAsync();
            var got = await r.CopyToHostAsync();
            for (int t = 0; t < threads * 2; t++)
                if (got[t] != expected) throw new Exception($"{what}: helper with a barrier, value {t}: {got[t]} (expected {expected})");
        }

        /// <summary>Two 64-bit sums in a loop that is the same for every thread, in the kernel and in a NoInlining helper.</summary>
        [TestMethod]
        public async Task LongSums_ThreadIndependentLoop_MatchHost() => await RunTest(async accelerator =>
        {
            const int threads = 4;
            foreach (int n in new[] { 1, 2, 3, 200 })
            {
                long tri = 8L * n * (n - 1), s0 = tri + 16L * n;
                using var count = accelerator.Allocate1D(new[] { n });
                using var r = accelerator.Allocate1D<long>(threads * 2);
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<long>>(ThreadIndependentLongSumsKernel)(threads, count.View, r.View);
                await accelerator.SynchronizeAsync();
                var got = await r.CopyToHostAsync();
                for (int t = 0; t < threads; t++)
                    if (got[t * 2] != s0 || got[t * 2 + 1] != tri)
                        throw new Exception($"kernel, {n} iterations, thread {t}: s0 {got[t * 2]} (expected {s0}), s1 {got[t * 2 + 1]} (expected {tri})");
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<long>>(ThreadIndependentLongSumsHelperKernel)(threads, count.View, r.View);
                await accelerator.SynchronizeAsync();
                got = await r.CopyToHostAsync();
                for (int t = 0; t < threads; t++)
                    if (got[t * 2] != s0 * 1000003L + tri || got[t * 2 + 1] != t)
                        throw new Exception($"helper, {n} iterations, thread {t}: {got[t * 2]} (expected {s0 * 1000003L + tri})");
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<long>>(ThreadIndependentLongSumsViewHelperKernel)(threads, count.View, r.View);
                await accelerator.SynchronizeAsync();
                got = await r.CopyToHostAsync();
                for (int t = 0; t < threads; t++)
                    if (got[t * 2] != s0 * 1000003L + tri || got[t * 2 + 1] != t)
                        throw new Exception($"view helper, {n} iterations, thread {t}: {got[t * 2]} (expected {s0 * 1000003L + tri})");
                if (accelerator.AcceleratorType == AcceleratorType.WebGL) continue; // no thread groups
                accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<long>>(ThreadIndependentLongSumsGroupedKernel)(new KernelConfig(1, threads), count.View, r.View);
                await accelerator.SynchronizeAsync();
                got = await r.CopyToHostAsync();
                for (int t = 0; t < threads; t++)
                    if (got[t * 2] != s0 || got[t * 2 + 1] != tri)
                        throw new Exception($"grouped kernel, {n} iterations, thread {t}: s0 {got[t * 2]} (expected {s0}), s1 {got[t * 2 + 1]} (expected {tri})");
            }
            // WebGPU only, where the guard is: Docs/kernels.md advises against a barrier in a NoInlining helper, and Wasm returns 0 for it.
            if (accelerator is WebGPUAccelerator) await LongSumBarrierHelpersRun(accelerator, "as created");
            // What the device does without the guard, in the log only: it shows when Apple has fixed its compiler.
            if (accelerator is WebGPUAccelerator webgpu && webgpu.Backend.GuardAppleCompiler)
            {
                try
                {
                    webgpu.Backend.GuardAppleCompiler = false;
                    using var count = accelerator.Allocate1D(new[] { 200 });
                    using var r = accelerator.Allocate1D<long>(2);
                    accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<long>>(ThreadIndependentLongSumsGroupedKernel)(new KernelConfig(1, 1), count.View, r.View);
                    await accelerator.SynchronizeAsync();
                    var got = await r.CopyToHostAsync();
                    Console.WriteLine($"[report] without the Apple loop guard: s0 {got[0]} (321600), s1 {got[1]} (318400): {(got[0] == 321600 && got[1] == 318400 ? "right" : "WRONG")}");
                }
                finally { webgpu.Backend.GuardAppleCompiler = true; }
            }
        });

        static void HalfScaleKernel(Index1D i, ArrayView<global::ILGPU.Half> a, ArrayView<global::ILGPU.Half> b) => b[i] = (global::ILGPU.Half)((float)a[i] * 1.5f);

        /// <summary>
        /// The text of a kernel that uses neither f16 nor subgroups is the same for every WebGPU preset (one embedded copy serves
        /// them all, Macs included), and a kernel that uses f16 still enables it.
        /// </summary>
        [TestMethod]
        public async Task PrecompiledShaders_DeviceFeatures_OnlyWhereUsed() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator)
                throw new UnsupportedTestException("device-free checks, run once (WebGPU lane).");
            const System.Reflection.BindingFlags any = System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Public;
            string Wgsl(string kernel, CapabilityProfile p) => ShaderCompiler.Generate(typeof(BackendTestBase).GetMethod(kernel, any)!, p).Source ?? throw new Exception(kernel + ": no WGSL");
            var baseline = Wgsl(nameof(ThreadIndependentLongSumsKernel), CapabilityProfiles.WebGPUBaseline);
            foreach (var p in new[] { CapabilityProfiles.WebGPUFull, CapabilityProfiles.WebGPUNoSubgroups, CapabilityProfiles.WebGPUSubgroups })
                if (Wgsl(nameof(ThreadIndependentLongSumsKernel), p) != baseline)
                    throw new Exception($"an integer kernel's WGSL for {p.Name} differs from {CapabilityProfiles.WebGPUBaseline.Name}");
            if (!Wgsl(nameof(HalfScaleKernel), CapabilityProfiles.WebGPUFull).Contains("enable f16;")) throw new Exception("a Half kernel does not enable f16 where the device has it");
            if (Wgsl(nameof(HalfScaleKernel), CapabilityProfiles.WebGPUBaseline).Contains("enable f16;")) throw new Exception("a Half kernel enables f16 where the device has none");
            await Task.CompletedTask;
        });

        static void GuardedDoubleKernel(Index1D i, ArrayView<double> a, ArrayView<double> b) => b[i] = a[i] * 1.1 + 0.3;

        /// <summary>
        /// Offline generation applies the profile's device guards. It ignored wgsl:f64-guarded up to 5.4.79, so the precompiler found
        /// every shader independent of the guard and a Mac loaded unguarded embedded shaders.
        /// </summary>
        [TestMethod]
        public async Task PrecompiledShaders_DeviceGuards_ReachTheCode() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webgpu)
                throw new UnsupportedTestException("device-free checks, run once (WebGPU lane).");
            const System.Reflection.BindingFlags any = System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Public;
            var plain = CapabilityProfiles.WebGPUFull;
            string Wgsl(string kernel, params string[] guards) =>
                ShaderCompiler.Generate(typeof(BackendTestBase).GetMethod(kernel, any)!, ProfileKeyMatch.With(plain, addFeatures: guards)).Source ?? throw new Exception(kernel + ": no WGSL");
            if (plain.EnabledFeatures.Contains(WebGPUBackend.F64GuardedFeature)) throw new Exception("the preset is already guarded: the check cannot tell");
            if (Wgsl(nameof(GuardedDoubleKernel)) == Wgsl(nameof(GuardedDoubleKernel), WebGPUBackend.F64GuardedFeature))
                throw new Exception("f64: the guarded profile gives the unguarded code");
            const string zero = "group_id.x >> 31u";
            foreach (var kernel in new[] { nameof(ThreadIndependentLongSumsKernel), nameof(ThreadIndependentLongSumsHelperKernel) })
            {
                if (Wgsl(kernel).Contains(zero)) throw new Exception(kernel + ": the unguarded profile has the loop guard");
                if (!Wgsl(kernel, WebGPUBackend.AppleGuardFeature).Contains(zero)) throw new Exception(kernel + ": the Apple profile has no loop guard");
            }
            // the guarded code runs (and is right) on this device too, whatever it is
            bool was = webgpu.Backend.GuardAppleCompiler;
            try
            {
                webgpu.Backend.GuardAppleCompiler = true;
                using var count = accelerator.Allocate1D(new[] { 200 });
                using var r = accelerator.Allocate1D<long>(2);
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<long>>(ThreadIndependentLongSumsHelperKernel)(1, count.View, r.View);
                await accelerator.SynchronizeAsync();
                var got = await r.CopyToHostAsync();
                if (got[0] != 321600L * 1000003L + 318400L) throw new Exception($"guarded helper: {got[0]}");
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<long>>(ThreadIndependentLongSumsViewHelperKernel)(1, count.View, r.View);
                await accelerator.SynchronizeAsync();
                got = await r.CopyToHostAsync();
                if (got[0] != 321600L * 1000003L + 318400L) throw new Exception($"guarded view helper: {got[0]}");
                await LongSumBarrierHelpersRun(accelerator, "guarded");
            }
            finally { webgpu.Backend.GuardAppleCompiler = was; }
        });
    }
}
