using System;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Views of shared memory as arguments of functions that stay calls. The compiler kept such a parameter "shared" inside of a view whose type said "generic": CUDA then read a view chosen between
    // shared and global memory with a generic access at the bare shared address (wrong values or an invalid address, without a message), a function that returns either did not compile, and
    // a Debug build of ILGPU stopped at every such function (2026-12-25).
    public abstract partial class BackendTestBase
    {
        const int SharedViewGroup = 8, SharedViewGroups = 5;

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int SharedViewSwap(ArrayView<int> from, ArrayView<int> to, int me, int size, int passes)
        {
            for (int p = 0; p < passes; p++)
            {
                to[me] = (from[(me + 1) % size] * 3 + p) & 0xffff;
                Group.Barrier();
                (from, to) = (to, from);
            }
            return from[me];
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static ArrayView<int> SharedViewPick(ArrayView<int> a, ArrayView<int> b, int number)
        {
            if (number > 5) return a.SubView(1, SharedViewGroup - 1);
            return b;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int SharedViewBranch(ArrayView<int> a, ArrayView<int> b, ArrayView<int> count, int me, int limit)
        {
            var view = b;
            if (me > limit)
            {
                Atomic.Add(ref count[0], 1);
                view = a.SubView(2, SharedViewGroup - 2);
            }
            return view[me & 3];
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int SharedViewLoop(ArrayView<int> v, ArrayView<int> w, int me, int passes)
        {
            int sum = 0;
            for (int i = 0; i < passes; i++)
            {
                sum = (sum * 3 + v[(me + i) % SharedViewGroup]) & 0xffff;
                (v, w) = (w, v);
            }
            return sum;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int SharedViewSum(ArrayView<int> view, int start, int count)
        {
            int sum = 0;
            for (int i = 0; i < count; i++) sum += view[start + i] * (i + 1);
            return sum;
        }

        static void SharedViewsTwoSharedKernel(ArrayView<int> output, int passes)
        {
            var a = SharedMemory.Allocate<int>(SharedViewGroup);
            var b = SharedMemory.Allocate<int>(SharedViewGroup);
            int me = Group.IdxX, i = Grid.GlobalIndex.X;
            a[me] = i * 10 + 1;
            b[me] = me * 5;
            Group.Barrier();
            output[i * 2] = SharedViewPick(a, b, me + passes)[me & 3];
            Group.Barrier();
            output[i * 2 + 1] = SharedViewSwap(a, b, me, Group.DimX, passes);
        }

        static void SharedViewsSharedOrGlobalKernel(ArrayView<int> output, ArrayView<int> global, ArrayView<int> count, int passes)
        {
            var a = SharedMemory.Allocate<int>(SharedViewGroup);
            int me = Group.IdxX, i = Grid.GlobalIndex.X;
            a[me] = i * 10 + 1;
            Group.Barrier();
            output[i * 3] = SharedViewPick(a, global, me + passes)[me & 3];
            output[i * 3 + 1] = SharedViewBranch(a, global, count, me, passes);
            output[i * 3 + 2] = SharedViewLoop(a, global, me, passes);
        }

        static void SharedViewsOneFunctionKernel(ArrayView<int> output, ArrayView<int> global)
        {
            var a = SharedMemory.Allocate<int>(SharedViewGroup);
            int me = Group.IdxX, i = Grid.GlobalIndex.X;
            a[me] = i * 10 + 1;
            Group.Barrier();
            output[i] = SharedViewSum(a, 0, SharedViewGroup) * 7 + SharedViewSum(global, me, SharedViewGroup);
        }

        // Shader languages have no pointer that changes: the browser backends may refuse a chosen view, with their own exception
        static async Task SharedViewsRun(Accelerator accelerator, Func<Task> run)
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no shared memory");
            try { await run(); }
            catch (Exception ex) when (accelerator.AcceleratorType == AcceleratorType.WebGPU)
            {
                for (var e = ex; e != null; e = e.InnerException)
                    if (e is UnsupportedKernelFeatureException) throw new UnsupportedTestException(e.Message);
                throw;
            }
        }

        static void SharedViewsCompare(int[] got, Func<int, int> expected, string what)
        {
            for (int i = 0; i < got.Length; i++)
                if (got[i] != expected(i)) throw new Exception($"{what}: value {i} = {got[i]}, expected {expected(i)}");
        }

        static int SharedViewOf(int thread, int element) => (thread / SharedViewGroup * SharedViewGroup + element) * 10 + 1;

        [TestMethod]
        public async Task SharedViews_InAFunction_ChangePlaces() => await RunTest(async accelerator =>
        {
            const int threads = SharedViewGroup * SharedViewGroups, passes = 3;
            using var output = accelerator.Allocate1D<int>(threads * 2);
            await SharedViewsRun(accelerator, async () =>
            {
                accelerator.LoadStreamKernel<ArrayView<int>, int>(SharedViewsTwoSharedKernel)(new KernelConfig(SharedViewGroups, SharedViewGroup), output.View, passes);
                await accelerator.SynchronizeAsync();
            });
            var swapped = new int[threads];
            for (int g = 0; g < SharedViewGroups; g++)
            {
                var from = new int[SharedViewGroup];
                for (int k = 0; k < SharedViewGroup; k++) from[k] = SharedViewOf(g * SharedViewGroup, k);
                for (int p = 0; p < passes; p++)
                {
                    var to = new int[SharedViewGroup];
                    for (int k = 0; k < SharedViewGroup; k++) to[k] = (from[(k + 1) % SharedViewGroup] * 3 + p) & 0xffff;
                    from = to;
                }
                from.CopyTo(swapped, g * SharedViewGroup);
            }
            SharedViewsCompare(await output.CopyToHostAsync<int>(), n =>
            {
                int i = n / 2, me = i % SharedViewGroup;
                return n % 2 == 1 ? swapped[i] : me + passes > 5 ? SharedViewOf(i, 1 + (me & 3)) : (me & 3) * 5;
            }, "two shared views");
        });

        [TestMethod]
        public async Task SharedViews_InAFunction_SharedOrGlobal() => await RunTest(async accelerator =>
        {
            const int threads = SharedViewGroup * SharedViewGroups, passes = 4;
            var values = ChosenViewInput(SharedViewGroup * 2);
            using var global = accelerator.Allocate1D(values);
            using var count = accelerator.Allocate1D(new int[1]);
            using var output = accelerator.Allocate1D<int>(threads * 3);
            await SharedViewsRun(accelerator, async () =>
            {
                accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(SharedViewsSharedOrGlobalKernel)(
                    new KernelConfig(SharedViewGroups, SharedViewGroup), output.View, global.View, count.View, passes);
                await accelerator.SynchronizeAsync();
            });
            SharedViewsCompare(await output.CopyToHostAsync<int>(), n =>
            {
                int i = n / 3, me = i % SharedViewGroup;
                if (n % 3 == 0) return me + passes > 5 ? SharedViewOf(i, 1 + (me & 3)) : values[me & 3];
                if (n % 3 == 1) return me > passes ? SharedViewOf(i, 2 + (me & 3)) : values[me & 3];
                int sum = 0;
                for (int p = 0; p < passes; p++)
                {
                    int at = (me + p) % SharedViewGroup;
                    sum = (sum * 3 + (p % 2 == 0 ? SharedViewOf(i, at) : values[at])) & 0xffff;
                }
                return sum;
            }, "shared or global");
            SharedViewsCompare(await count.CopyToHostAsync<int>(), _ => (SharedViewGroup - 1 - passes) * SharedViewGroups, "threads in the branch");
        });

        [TestMethod]
        public async Task SharedViews_OneFunctionForSharedAndGlobal() => await RunTest(async accelerator =>
        {
            const int threads = SharedViewGroup * SharedViewGroups;
            var values = ChosenViewInput(SharedViewGroup * 2);
            using var global = accelerator.Allocate1D(values);
            using var output = accelerator.Allocate1D<int>(threads);
            await SharedViewsRun(accelerator, async () =>
            {
                accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(SharedViewsOneFunctionKernel)(new KernelConfig(SharedViewGroups, SharedViewGroup), output.View, global.View);
                await accelerator.SynchronizeAsync();
            });
            SharedViewsCompare(await output.CopyToHostAsync<int>(), i =>
            {
                int shared = 0, own = 0;
                for (int k = 0; k < SharedViewGroup; k++) { shared += SharedViewOf(i, k) * (k + 1); own += values[i % SharedViewGroup + k] * (k + 1); }
                return shared * 7 + own;
            }, "one function");
        });
    }
}
