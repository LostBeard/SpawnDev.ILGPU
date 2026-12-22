using System;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // A static field a kernel reads is a constant in its shader. A static readonly one can be computed at startup (a setting, the
    // environment), so a shader stored by one session, or generated on a build machine, can hold another value than this session has.
    // The assemblies are the same then; only the recorded values tell (ShaderArtifact.StaticValues).
    public abstract partial class BackendTestBase
    {
        public struct StoredStaticPair
        {
            public int Add;
            public float Unused;
        }

        private static class StoredStatics
        {
            // computed, so that the C# compiler cannot put the numbers into the kernel's IL
            public static readonly int Factor = int.Parse("3");
            public static readonly StoredStaticPair Pair = new() { Add = int.Parse("10"), Unused = 1f };
            public static int Mutable = 3;
        }

        private static void StoredStatics_ReadonlyKernel(Index1D i, ArrayView<int> output) =>
            output[i] = i * StoredStatics.Factor + StoredStatics.Pair.Add;

        private static void StoredStatics_NoStaticsKernel(Index1D i, ArrayView<int> output) => output[i] = i * 7;

        private static void StoredStatics_MutableKernel(Index1D i, ArrayView<int> output) => output[i] = i * StoredStatics.Mutable;

        // what another session would have computed at its startup
        private static void SetStoredStatics(int factor, int add)
        {
            Unsafe.AsRef(in StoredStatics.Factor) = factor;
            Unsafe.AsRef(in StoredStatics.Pair).Add = add;
        }

        [TestMethod]
        public async Task ShaderStore_ChangedStaticReadonlyValue_IsGeneratedAgain()
        {
            const int n = 64;

            // A fresh context each time: ILGPU keeps a kernel's IR, constants included, in the context.
            async Task Run(string phase, int factor, int add)
            {
                var (context, accelerator) = await CreateAcceleratorAsync();
                try
                {
                    if (accelerator is not WebGPUAccelerator)
                        throw new UnsupportedTestException("WebGPU-only (stored shaders are WebGPU).");
                    using var a = accelerator.Allocate1D<int>(n);
                    using var b = accelerator.Allocate1D<int>(n);
                    accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(StoredStatics_ReadonlyKernel)((Index1D)n, a.View);
                    accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(StoredStatics_NoStaticsKernel)((Index1D)n, b.View);
                    await accelerator.SynchronizeAsync();
                    var ra = await a.CopyToHostAsync<int>();
                    var rb = await b.CopyToHostAsync<int>();
                    for (int i = 0; i < n; i++)
                    {
                        if (ra[i] != i * factor + add)
                            throw new Exception($"{phase}: [{i}] = {ra[i]}, expected {i * factor + add} (static readonly values {factor} and {add})");
                        if (rb[i] != i * 7) throw new Exception($"{phase}: kernel without static fields: [{i}] = {rb[i]}, expected {i * 7}");
                    }
                }
                finally
                {
                    accelerator.Dispose();
                    context.Dispose();
                }
            }

            int imported = 0;
            void NextSession(string json)
            {
                ShaderArtifactCache.Clear();
                ShaderArtifactCache.ResetStats();
                // the accelerator's own startup kernels are in the export too
                foreach (var name in new[] { nameof(StoredStatics_ReadonlyKernel), nameof(StoredStatics_NoStaticsKernel) })
                    if (!json.Contains(name, StringComparison.Ordinal)) throw new Exception($"The export does not contain {name} ({KernelSourceStamps.LastFailure}).");
                imported = ShaderArtifactSerializer.ImportCache(json);
            }

            // every stored shader is loaded once, so what is not stale is used
            void Expect(string phase, long stale)
            {
                long hits = imported - stale;
                if (ShaderArtifactCache.StaleRejected != stale || ShaderArtifactCache.IrSkippedHits != hits)
                    throw new Exception($"{phase}: stale={ShaderArtifactCache.StaleRejected} (expected {stale}), stored shaders used={ShaderArtifactCache.IrSkippedHits} (expected {hits} of {imported})");
            }

            try
            {
                ShaderArtifactCache.Clear();
                ShaderArtifactCache.ResetStats();
                await Run("first session", 3, 10);
                var json = ShaderArtifactSerializer.ExportCache();

                NextSession(json);
                await Run("same values", 3, 10);
                Expect("same values", stale: 0);

                NextSession(json);
                SetStoredStatics(5, 10);
                await Run("changed number", 5, 10);
                Expect("changed number", stale: 1);

                NextSession(json);
                SetStoredStatics(3, 20);
                await Run("changed field of a struct", 3, 20);
                Expect("changed field of a struct", stale: 1);
            }
            finally
            {
                SetStoredStatics(3, 10);
                ShaderArtifactCache.Clear();
            }
        }

        // StaticFieldMode.MutableStaticFields compiles the values static fields have at load time. A second accelerator of the
        // same session has to see the new value too, on every backend.
        [TestMethod]
        public async Task ShaderCache_MutableStaticField_NewContextGetsTheCurrentValue()
        {
            const int n = 64;
            AcceleratorType type;
            {
                var (context, accelerator) = await CreateAcceleratorAsync();
                type = accelerator.AcceleratorType;
                accelerator.Dispose();
                context.Dispose();
            }

            async Task Run(int value)
            {
                StoredStatics.Mutable = value;
                using var context = await Context.CreateAsync(async b =>
                {
                    b.StaticFields(StaticFieldMode.MutableStaticFields);
                    await b.AllAcceleratorsAsync();
                });
                Device? device = null;
                foreach (var d in context.Devices) if (d.AcceleratorType == type) { device = d; break; }
                if (device is null) throw new UnsupportedTestException($"No {type} device in a context with every backend.");
                using var accelerator = await device.CreateAcceleratorAsync(context);
                using var a = accelerator.Allocate1D<int>(n);
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(StoredStatics_MutableKernel)((Index1D)n, a.View);
                await accelerator.SynchronizeAsync();
                var r = await a.CopyToHostAsync<int>();
                for (int i = 0; i < n; i++)
                    if (r[i] != i * value) throw new Exception($"{type}: static field = {value}: [{i}] = {r[i]}, expected {i * value}");
            }

            try
            {
                await Run(3);
                await Run(5);
            }
            finally { StoredStatics.Mutable = 3; }
        }
    }
}
