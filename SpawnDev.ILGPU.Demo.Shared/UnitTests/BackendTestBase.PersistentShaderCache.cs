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
    }
}
