using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // An explicitly grouped launch runs exactly the groups it was given. WebGPU allows 65535 groups per dimension; a longer 1D launch was
    // sent as 65535 x ceil(groups / 65535), so up to 65534 groups too many ran, with a Grid.DimX that counted them (found by Tuvok, 2026-12-22).
    public abstract partial class BackendTestBase
    {
        static void SurplusGroups_CountKernel(ArrayView<int> o, ArrayView<int> count)
        {
            Atomic.Add(ref count[0], 1);
            int i = Grid.IdxX;
            if (i < o.Length) o[i] = i * 7 + (Grid.DimX == 70001 ? 0 : 1);
        }

        static void SurplusGroups_BarrierKernel(ArrayView<int> o, ArrayView<int> count)
        {
            var sum = SharedMemory.Allocate<int>(4);
            sum[Group.IdxX] = Group.IdxX + 1;
            Group.Barrier();
            int total = sum[0] + sum[1] + sum[2] + sum[3];
            Atomic.Add(ref count[0], 1);
            int i = Grid.IdxX * 4 + Group.IdxX;
            if (i < o.Length) o[i] = i * 3 + total + (Grid.DimX == 70001 ? 0 : 1);
        }

        static void SurplusGroups_Count2DKernel(ArrayView<int> o, ArrayView<int> count)
        {
            Atomic.Add(ref count[0], 1);
            int i = Grid.IdxY * 70001 + Grid.IdxX;
            if (i < o.Length) o[i] = i * 5 + (Grid.DimX == 70001 && Grid.DimY == 2 ? 0 : 1);
        }

        // reads all three group indices: the surplus of X must not show up in Y or Z
        static void SurplusGroups_AllIndicesKernel(ArrayView<int> o, ArrayView<int> count)
        {
            Atomic.Add(ref count[0], 1);
            int i = Grid.IdxX;
            if (i < o.Length) o[i] = i + Grid.IdxY * 1000000 + Grid.IdxZ * 2000000 + (Grid.DimX == 70001 && Grid.DimY == 1 && Grid.DimZ == 1 ? 0 : 1);
        }

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
        static int SurplusGroups_Helper(int factor) => (Grid.IdxX * factor + 1) ^ (Grid.DimX * 3);

        static void SurplusGroups_HelperKernel(ArrayView<int> o, ArrayView<int> count)
        {
            Atomic.Add(ref count[0], 1);
            o[Grid.IdxX] = SurplusGroups_Helper(3);
        }

        async Task SurplusGroups_Check(Accelerator accelerator, Action<KernelConfig, ArrayView<int>, ArrayView<int>> kernel, KernelConfig config, int threads, Func<int, int> want)
        {
            using var o = accelerator.Allocate1D<int>(threads);
            using var count = accelerator.Allocate1D<int>(1);
            o.MemSetToZero();
            count.MemSetToZero();
            kernel(config, o.View.BaseView, count.View.BaseView);
            await accelerator.SynchronizeAsync();
            int ran = (await count.CopyToHostAsync<int>())[0];
            if (ran != threads) throw new Exception($"on {BackendName}: {ran} threads ran, expected {threads}");
            var got = await o.CopyToHostAsync<int>();
            for (int i = 0; i < threads; i++)
                if (got[i] != want(i)) throw new Exception($"on {BackendName}: element {i} = {got[i]}, expected {want(i)}");
        }

        void SurplusGroups_NeedsAtomics(Accelerator accelerator)
        {
            if (accelerator is SpawnDev.ILGPU.WebGL.WebGLAccelerator) throw new UnsupportedTestException("WebGL has no atomics");
        }

        /// <summary>70001 groups of one thread (a prime, so no exact rectangle of groups exists).</summary>
        [TestMethod]
        public async Task SurplusGroups_1D() => await RunTest(async accelerator =>
        {
            SurplusGroups_NeedsAtomics(accelerator);
            await SurplusGroups_Check(accelerator, accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(SurplusGroups_CountKernel), new KernelConfig(70001, 1), 70001, i => i * 7);
        });

        /// <summary>The same with a barrier: no thread may leave early.</summary>
        [TestMethod]
        public async Task SurplusGroups_1D_WithABarrier() => await RunTest(async accelerator =>
        {
            SurplusGroups_NeedsAtomics(accelerator);
            await SurplusGroups_Check(accelerator, accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(SurplusGroups_BarrierKernel), new KernelConfig(70001, 4), 280004, i => i * 3 + 10);
        });

        /// <summary>A kernel that reads Grid.IdxY and Grid.IdxZ, launched with groups in X only.</summary>
        [TestMethod]
        public async Task SurplusGroups_1D_ReadingEveryIndex() => await RunTest(async accelerator =>
        {
            SurplusGroups_NeedsAtomics(accelerator);
            await SurplusGroups_Check(accelerator, accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(SurplusGroups_AllIndicesKernel), new KernelConfig(70001, 1), 70001, i => i);
        });

        /// <summary>The group index and count read in a helper that stays a call, below and above the limit.</summary>
        [TestMethod]
        public async Task SurplusGroups_InAHelper() => await RunTest(async accelerator =>
        {
            SurplusGroups_NeedsAtomics(accelerator);
            var kernel = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(SurplusGroups_HelperKernel);
            await SurplusGroups_Check(accelerator, kernel, new KernelConfig(100, 1), 100, i => (i * 3 + 1) ^ 300);
            await SurplusGroups_Check(accelerator, kernel, new KernelConfig(70001, 1), 70001, i => (i * 3 + 1) ^ 210003);
        });

        /// <summary>A 2D grid whose X has no divisor that brings it under the limit.</summary>
        [TestMethod]
        public async Task SurplusGroups_2D() => await RunTest(async accelerator =>
        {
            SurplusGroups_NeedsAtomics(accelerator);
            await SurplusGroups_Check(accelerator, accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(SurplusGroups_Count2DKernel),
                new KernelConfig(new Index2D(70001, 2), new Index2D(1, 1)), 140002, i => i * 5);
        });
    }
}
