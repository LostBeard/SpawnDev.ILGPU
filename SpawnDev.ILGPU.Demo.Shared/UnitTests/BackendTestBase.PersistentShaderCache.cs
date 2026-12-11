using System;
using System.Linq;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Geordi (Codecs, 2026-12-09): every page load translated each kernel from IL to WGSL again in the page's .NET; Codecs' WebP
    // warm-up (~229 kernels) took ~26 s on an RTX 4070 and ~66 s on an RTX 2060, nearly all of it that translation. ILGPU had the
    // session export / import (ShaderArtifactSerializer) and ML its own OPFS store; PersistentShaderCache is that store for every
    // library on a page (opt-in). This test stores a kernel this page generated, then imports the file as the next visit would.
    public abstract partial class BackendTestBase
    {
        static void PersistentShaderCacheKernel(Index1D i, ArrayView<int> a) => a[i] = i * 7 + 3;

        [TestMethod(Timeout = 120000)]
        public async Task PersistentShaderCache_StoresThenReimports_TheKernelThisPageGenerated() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType != AcceleratorType.WebGPU || !OperatingSystem.IsBrowser())
                throw new UnsupportedTestException("browser WebGPU only (the store is OPFS; the export holds WebGPU shaders)");
            bool wasEnabled = PersistentShaderCache.Enabled;
            int wasMax = PersistentShaderCache.MaxBytes;
            try
            {
                await PersistentShaderCache.ClearAsync();          // no stored file; this page's import state forgotten
                PersistentShaderCache.Enabled = true;
                PersistentShaderCache.MaxBytes = int.MaxValue;     // the export holds every kernel this test page generated so far
                await PersistentShaderCache.ImportOnceAsync();
                if (PersistentShaderCache.LastImported != 0)
                    throw new Exception($"imported {PersistentShaderCache.LastImported} kernels from a store that was just cleared");

                // a kernel this page has not generated yet: a miss, generated, registered, and the store rewritten in the background
                var method = typeof(BackendTestBase).GetMethod(nameof(PersistentShaderCacheKernel), System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!;
                var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(PersistentShaderCacheKernel);
                using var buffer = accelerator.Allocate1D<int>(64);
                kernel((int)buffer.Length, buffer.View);
                var got = await buffer.CopyToHostAsync();
                for (int i = 0; i < got.Length; i++)
                    if (got[i] != i * 7 + 3) throw new Exception($"kernel[{i}] = {got[i]}, want {i * 7 + 3}");
                await PersistentShaderCache.FlushAsync();
                if (PersistentShaderCache.LastExportBytes <= 0)
                    throw new Exception("nothing was stored after the page generated a new kernel");

                // the next visit: this page's shader registry and import state forgotten, the stored file read back from OPFS
                string kernelId = ShaderArtifactCache.KernelId(method);
                ShaderArtifactCache.Clear();
                PersistentShaderCache.ResetForTest();
                await PersistentShaderCache.ImportOnceAsync();
                if (PersistentShaderCache.LastImported <= 0)
                    throw new Exception($"the stored file ({PersistentShaderCache.LastExportBytes:N0} bytes) imported no kernels");
                if (!ShaderArtifactCache.Snapshot().Any(e => e.KernelId == kernelId))
                    throw new Exception($"the stored file ({PersistentShaderCache.LastImported} kernels) lacks the kernel this page generated ({kernelId})");
                Console.WriteLine($"PersistentShaderCache: stored {PersistentShaderCache.LastExportBytes:N0} bytes, imported {PersistentShaderCache.LastImported} kernels in {PersistentShaderCache.LastImportMs:F0} ms");
            }
            finally
            {
                await PersistentShaderCache.ClearAsync();          // leave no file behind for the other tests on this origin
                PersistentShaderCache.MaxBytes = wasMax;
                PersistentShaderCache.Enabled = wasEnabled;
            }
        });

        static void PersistentShaderCacheAgingKernel(Index1D i, ArrayView<int> a) => a[i] = i * 3 + 1;

        // 5.4.71: the persistent store's name no longer changes with every app build (Lore: each SpawnGen deploy started every
        // visitor cold), so kernels an app no longer has must age out instead: an exported shader carries the visits in a row
        // that did not use it, and an export with a limit leaves out the shaders past it. Visits simulated by re-importing.
        [TestMethod(Timeout = 120000)]
        public async Task ShaderExport_UnusedShadersAgeOut_UsedOnesStartOver() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType != AcceleratorType.WebGPU)
                throw new UnsupportedTestException("WebGPU only (the export holds WebGPU shaders)");
            var method = typeof(BackendTestBase).GetMethod(nameof(PersistentShaderCacheAgingKernel), System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!;
            string kernelId = ShaderArtifactCache.KernelId(method);
            using var buffer = accelerator.Allocate1D<int>(64);
            async Task Use()
            {
                accelerator.ClearCache(ClearCacheMode.Everything);   // reach the shader store, not the accelerator's kernel cache
                var k = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(PersistentShaderCacheAgingKernel);
                k((int)buffer.Length, buffer.View);
                var got = await buffer.CopyToHostAsync();
                if (got[5] != 16) throw new Exception($"kernel result {got[5]}, want 16");
            }
            string Export(int max)
            {
                using var ms = new System.IO.MemoryStream();
                ShaderArtifactSerializer.ExportCacheTo(ms, max);
                return System.Text.Encoding.UTF8.GetString(ms.ToArray());
            }
            int UnusedOf(string json)
            {
                using var doc = System.Text.Json.JsonDocument.Parse(json);
                foreach (var e in doc.RootElement.GetProperty("Entries").EnumerateArray())
                    if (e.GetProperty("KernelId").GetString() == kernelId) return e.GetProperty("UnusedVisits").GetInt32();
                return -1;   // not exported
            }
            void NewVisit(string stored)
            {
                ShaderArtifactCache.Clear();
                if (ShaderArtifactSerializer.ImportCache(stored) <= 0) throw new Exception("the import registered nothing");
            }

            await Use();                                   // visit 1: generated here
            var v1 = Export(1);
            if (UnusedOf(v1) != 0) throw new Exception($"a shader this visit generated: UnusedVisits {UnusedOf(v1)}, want 0");
            NewVisit(v1);                                  // visit 2: imported, not used
            var v2 = Export(1);
            var v2Again = Export(1);
            if (UnusedOf(v2) != 1 || UnusedOf(v2Again) != 1) throw new Exception($"one unused visit: {UnusedOf(v2)} / again {UnusedOf(v2Again)}, want 1 / 1 (a visit counts once however often it exports)");
            NewVisit(v2);                                  // visit 3: imported, not used: past the limit of 1
            var v3 = Export(1);
            if (UnusedOf(v3) != -1) throw new Exception($"two unused visits with a limit of 1: still exported (UnusedVisits {UnusedOf(v3)})");
            if (UnusedOf(Export(int.MaxValue)) != 2) throw new Exception("without a limit it must still be exported, with UnusedVisits 2");
            NewVisit(v2);                                  // visit 3': imported and used: starts over
            await Use();
            var v3Used = Export(1);
            if (UnusedOf(v3Used) != 0) throw new Exception($"an imported shader this visit used: UnusedVisits {UnusedOf(v3Used)}, want 0");
            Console.WriteLine("[ShaderExport] aging: generated 0, unused 1, past the limit dropped, used again 0");
        });
    }
}
