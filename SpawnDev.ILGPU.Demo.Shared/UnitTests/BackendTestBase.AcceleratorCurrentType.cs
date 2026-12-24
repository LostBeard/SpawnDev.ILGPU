using System;
using System.Collections.Generic;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Accelerator.CurrentType in a kernel, and the inline-PTX guard built on it (2026-11-30).
    // Before: the browser backends (WebGPU, WebGL, Wasm) ran no accelerator specializer, so the IR value of
    // Accelerator.CurrentType reached their code generators, which have no code for it: the documented guard
    // `if (CudaAsm.IsSupported) { CudaAsm.Emit(...) } else { fallback }` did not compile there (WebGPU / Wasm: "unhandled IR
    // value type 'AcceleratorTypeValue'"). And an UNGUARDED CudaAsm.Emit compiled to nothing on WebGPU, WebGL, Wasm, OpenCL
    // and Velocity: the kernel ran without the instruction and returned wrong values.
    // After: every backend folds Accelerator.CurrentType to its own type with the compares built on it (AcceleratorSpecializer,
    // BrowserAcceleratorSpecializer), the guarded branch for other backends is removed, and an inline PTX block that still
    // reaches a non-PTX generator throws at load.
    public abstract partial class BackendTestBase
    {
        // CUDA: the PTX arms (x * 3 + 1, x ^ 0xA5A5A5A5); every other backend: the C# arms (x * 5 + 2, x ^ 0x5A5A5A5A)
        static void GuardedPtxKernel(Index1D i, ArrayView<uint> a, ArrayView<uint> o)
        {
            uint x = a[i];
            uint r;
            if (CudaAsm.IsSupported)
                CudaAsm.Emit("mad.lo.u32 %0, %1, %2, %3;", out r, x, 3u, 1u);
            else
                r = x * 5u + 2u;
            o[i * 2] = r;
            o[i * 2 + 1] = GuardedPtxNegatedHelper(x);
        }

        // the guard negated, in a helper that is not inlined: the fold must reach callees and a compare of a compare
        [MethodImpl(MethodImplOptions.NoInlining)]
        static uint GuardedPtxNegatedHelper(uint x)
        {
            uint s;
            if (!CudaAsm.IsSupported)
                s = x ^ 0x5A5A5A5Au;
            else
                CudaAsm.Emit("xor.b32 %0, %1, %2;", out s, x, 0xA5A5A5A5u);
            return s;
        }

        // a dead inline PTX arm behind a constant that appears only once the helper is inlined (no Accelerator.CurrentType
        // involved): every backend must drop it before its generator. Wasm had no late UnreachableCodeElimination, so the
        // arm reached its generator (the trimmed Demo turned CudaAsm.IsSupported into this shape, 2026-11-30).
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static bool DeadPtxArmFlag(int mode) => mode == 3;

        static void DeadPtxArmKernel(Index1D i, ArrayView<uint> a, ArrayView<uint> o)
        {
            uint x = a[i];
            uint r;
            if (DeadPtxArmFlag(2))
                CudaAsm.Emit("add.u32 %0, %1, %2;", out r, x, 9u);
            else
                r = x ^ 0x0F0F0F0Fu;
            o[i] = r;
        }

        // the accelerator type itself, and a switch on it
        static void CurrentTypeKernel(Index1D i, ArrayView<int> o)
        {
            o[i * 2] = (int)Accelerator.CurrentType;
            int tag;
            switch (Accelerator.CurrentType)
            {
                case AcceleratorType.CPU: tag = 10; break;
                case AcceleratorType.Velocity: tag = 11; break;
                case AcceleratorType.Cuda: tag = 12; break;
                case AcceleratorType.OpenCL: tag = 13; break;
                case AcceleratorType.WebGPU: tag = 14; break;
                case AcceleratorType.WebGL: tag = 15; break;
                case AcceleratorType.Wasm: tag = 16; break;
                default: tag = -1; break;
            }
            o[i * 2 + 1] = tag + i;
        }

        // inline PTX with no guard: CUDA only
        static void UnguardedPtxKernel(Index1D i, ArrayView<uint> a, ArrayView<uint> o)
        {
            CudaAsm.Emit("add.u32 %0, %1, %2;", out uint r, a[i], 7u);
            o[i] = r;
        }

        static int CurrentTypeTag(AcceleratorType type) => type switch
        {
            AcceleratorType.CPU => 10,
            AcceleratorType.Velocity => 11,
            AcceleratorType.Cuda => 12,
            AcceleratorType.OpenCL => 13,
            AcceleratorType.WebGPU => 14,
            AcceleratorType.WebGL => 15,
            AcceleratorType.Wasm => 16,
            _ => -1,
        };

        [TestMethod]
        public async Task CudaAsm_IsSupportedGuard_RunsPtxOnCudaAndTheFallbackElsewhere() => await RunTest(async accelerator =>
        {
            const int n = 1 << 16;
            var a = new uint[n];
            for (int k = 0; k < n; k++) a[k] = unchecked((uint)k * 2654435761u + 12345u);
            using var ab = accelerator.Allocate1D(a);
            using var ob = accelerator.Allocate1D<uint>(n * 2);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<uint>, ArrayView<uint>>(GuardedPtxKernel);
            kernel((Index1D)n, ab.View, ob.View);
            var got = await ob.CopyToHostAsync<uint>();
            bool cuda = accelerator.AcceleratorType == AcceleratorType.Cuda;
            for (int k = 0; k < n; k++)
            {
                uint x = a[k];
                uint want0 = cuda ? unchecked(x * 3u + 1u) : unchecked(x * 5u + 2u);
                uint want1 = cuda ? x ^ 0xA5A5A5A5u : x ^ 0x5A5A5A5Au;
                if (got[k * 2] != want0 || got[k * 2 + 1] != want1)
                    throw new Exception($"{accelerator.AcceleratorType} [{k}]: got {got[k * 2]}, {got[k * 2 + 1]}, expected {want0}, {want1} " +
                        $"(the {(cuda ? "PTX" : "C# fallback")} arms)");
            }
        });

        [TestMethod]
        public async Task CudaAsm_DeadArmBehindAConstant_IsDroppedOnEveryBackend() => await RunTest(async accelerator =>
        {
            const int n = 1 << 16;
            var a = new uint[n];
            for (int k = 0; k < n; k++) a[k] = unchecked((uint)k * 2246822519u + 7u);
            using var ab = accelerator.Allocate1D(a);
            using var ob = accelerator.Allocate1D<uint>(n);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<uint>, ArrayView<uint>>(DeadPtxArmKernel);
            kernel((Index1D)n, ab.View, ob.View);
            var got = await ob.CopyToHostAsync<uint>();
            for (int k = 0; k < n; k++)
                if (got[k] != (a[k] ^ 0x0F0F0F0Fu))
                    throw new Exception($"{accelerator.AcceleratorType} [{k}]: got {got[k]}, expected {a[k] ^ 0x0F0F0F0Fu} (the live arm)");
        });

        [TestMethod]
        public async Task AcceleratorCurrentType_InKernel_IsTheBackendsType() => await RunTest(async accelerator =>
        {
            const int n = 1 << 16;
            using var ob = accelerator.Allocate1D<int>(n * 2);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(CurrentTypeKernel);
            // the CPU accelerator runs the kernel's own IL, where the property returns CPU: its type too
            var type = accelerator.AcceleratorType;
            int tag = CurrentTypeTag(type);
            if (tag < 0)
                throw new UnsupportedTestException($"{type}: no expected tag for this accelerator type");
            // Velocity runs small launches, and the wide ones that are faster there, as the kernel's own IL on the processor: until
            // 5.4.97 the type was CPU in those. Several wide launches, so that both ways are taken.
            var launches = new List<int> { 1, 5, 200, n };
            if (type == AcceleratorType.Velocity) for (int l = 0; l < 12; l++) launches.Add(n);
            foreach (int size in launches)
            {
                ob.MemSetToZero();
                kernel((Index1D)size, ob.View);
                var got = await ob.CopyToHostAsync<int>();
                for (int k = 0; k < size; k++)
                    if (got[k * 2] != (int)type || got[k * 2 + 1] != tag + k)
                        throw new Exception($"{type} [{k}] of {size}: Accelerator.CurrentType = {got[k * 2]} (switch {got[k * 2 + 1]}), " +
                            $"expected {(int)type} (switch {tag + k})");
            }
            if (Accelerator.CurrentType != AcceleratorType.CPU)
                throw new Exception($"{type}: after the launches the program itself sees {Accelerator.CurrentType}");
        });

        // The trimmer must not fold Accelerator.CurrentType into its callers. Its managed getter used to be
        // `=> AcceleratorType.CPU`, so ILLink treated it as a constant and replaced the call in every trimmed assembly with
        // the literal 0: in the trimmed Demo, CudaAsm.get_IsSupported was `ldc.i4.0 ldc.i4.2 ceq ret`, the kernel never saw
        // Accelerator.CurrentType, CUDA would never run the guarded PTX, and Wasm kept the dead PTX arm (2026-11-30). In a
        // trimmed app (every browser lane) this reads the linked ILGPU.dll; on desktop the untrimmed one.
        [TestMethod]
        public async Task AcceleratorCurrentType_IsNotFoldedByTheTrimmer() => await RunTest(async accelerator =>
        {
            var getter = typeof(CudaAsm).GetProperty(nameof(CudaAsm.IsSupported))!.GetMethod!;
            var il = getter.GetMethodBody()?.GetILAsByteArray()
                ?? throw new UnsupportedTestException("CudaAsm.IsSupported has no IL body here (IL stripped)");
            bool callsCurrentType = false;
            for (int k = 0; k + 4 < il.Length; k++)
            {
                if (il[k] != 0x28) continue;   // call <token>
                int token = BitConverter.ToInt32(il, k + 1);
                MethodBase? target = null;
                try { target = getter.Module.ResolveMethod(token); } catch (ArgumentException) { }
                if (target != null && target.Name == "get_" + nameof(Accelerator.CurrentType) && target.DeclaringType == typeof(Accelerator))
                {
                    callsCurrentType = true;
                    break;
                }
            }
            if (!callsCurrentType)
                throw new Exception("CudaAsm.IsSupported no longer calls Accelerator.CurrentType (IL: " +
                    BitConverter.ToString(il) + "): the trimmer folded the property to a constant, so kernels never see the backend's type");
            await Task.CompletedTask;
        });

        [TestMethod]
        public async Task CudaAsm_Unguarded_RunsOnCudaAndFailsToLoadElsewhere() => await RunTest(async accelerator =>
        {
            const int n = 1 << 16;
            var a = new uint[n];
            for (int k = 0; k < n; k++) a[k] = unchecked((uint)k * 40503u + 9u);
            using var ab = accelerator.Allocate1D(a);
            using var ob = accelerator.Allocate1D<uint>(n);
            var type = accelerator.AcceleratorType;
            if (type == AcceleratorType.Cuda)
            {
                var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<uint>, ArrayView<uint>>(UnguardedPtxKernel);
                kernel((Index1D)n, ab.View, ob.View);
                var got = await ob.CopyToHostAsync<uint>();
                for (int k = 0; k < n; k++)
                    if (got[k] != unchecked(a[k] + 7u))
                        throw new Exception($"Cuda [{k}]: got {got[k]}, expected {unchecked(a[k] + 7u)}");
                return;
            }
            if (type == AcceleratorType.CPU)
            {
                // The CPU accelerator runs the kernel's own IL, where CudaAsm.Emit is a managed method that throws
                // NotImplementedException: the kernel loads and the LAUNCH fails (loud, not wrong values).
                var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<uint>, ArrayView<uint>>(UnguardedPtxKernel);
                Exception? runError = null;
                try
                {
                    kernel((Index1D)n, ab.View, ob.View);
                    await accelerator.SynchronizeAsync();
                }
                catch (Exception ex)
                {
                    runError = ex;
                }
                if (runError == null || !runError.ToString().Contains(nameof(NotImplementedException)) || !runError.ToString().Contains("CudaAsm.Emit"))
                    throw new Exception($"CPU: an unguarded CudaAsm.Emit must fail its launch with NotImplementedException from CudaAsm.Emit, got: {runError?.ToString() ?? "no error"}");
                return;
            }
            // On a generated-code backend the block cannot run: the LOAD must fail, naming the feature. It used to compile to nothing
            // (WebGPU, WebGL, Wasm, OpenCL, Velocity) and the kernel returned its input buffer's garbage.
            Exception? loadError = null;
            try
            {
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<uint>, ArrayView<uint>>(UnguardedPtxKernel);
            }
            catch (Exception ex)
            {
                loadError = ex;
            }
            if (loadError == null)
                throw new Exception($"{type}: a kernel with an unguarded CudaAsm.Emit loaded (it would run without the instruction)");
            string text = loadError.ToString();
            if (!text.Contains("CudaAsm.Emit (inline PTX)"))
                throw new Exception($"{type}: loading the unguarded CudaAsm.Emit kernel failed, but not with the inline PTX error: {loadError}");
            if (IsBrowserBackend(type) && !text.Contains(nameof(global::SpawnDev.ILGPU.UnsupportedKernelFeatureException)))
                throw new Exception($"{type}: expected UnsupportedKernelFeatureException, got: {loadError}");
            Console.WriteLine($"[CudaAsm] {type}: unguarded inline PTX rejected at load: {loadError.GetBaseException().Message}");
        });
    }
}
