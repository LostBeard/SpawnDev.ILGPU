using System;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // The group model on every backend, and what WebGL must refuse (2026-12-01).
    //
    // WebGL runs a kernel as a vertex shader: one vertex per thread, no group memory, no barriers, and no thread sees
    // another's writes during a dispatch. SharedMemory.Allocate (a private array per thread), Group.Barrier (no code) and
    // Group.Broadcast (the thread's own value) are therefore exact in a group of ONE thread and impossible in a larger
    // one. Until 2026-12-01 a larger group ran anyway, with silent wrong results; WebGL now refuses that launch with
    // UnsupportedKernelFeatureException naming the feature, and still runs one-thread groups (a kernel that is only loaded
    // there, or launched with one-thread groups, keeps working). Dynamic shared memory cannot be sized in GLSL: refused at
    // load. The group INDEX model needs no communication and WebGL runs it: Grid.Idx / Group.Idx / Grid.Dim / Group.Dim in
    // X, Y and Z (Y and Z were 0 / 1 there, an implicitly grouped launch had a 1x1 grid so Grid.GlobalIndex was 0 in every
    // thread, and a [NoInlining] helper read 0 for all). Every test runs on every backend.
    public abstract partial class BackendTestBase
    {
        const int GmGroup = 32;   // <= the CPU accelerator's 64-thread group cap
        const int GmGroups = 4;

        /// <summary>Runs a kernel launch that WebGL must refuse with the named feature; null on WebGL (refused as it must be).</summary>
        static async Task<int[]?> RunOrExpectWebGLRefusal(Accelerator accelerator, string feature, Func<Task<int[]>> run)
        {
            Exception? error = null;
            int[]? got = null;
            try { got = await run(); }
            catch (Exception e) { error = e; }
            if (accelerator.AcceleratorType == AcceleratorType.WebGL)
            {
                if (error == null)
                    throw new Exception($"WebGL: a kernel using {feature} ran in groups of {GmGroup} threads (out[1] = {got![1]}); " +
                        "WebGL has no group memory or barriers and must refuse the launch");
                var unsupported = error as UnsupportedKernelFeatureException ?? error.InnerException as UnsupportedKernelFeatureException;
                if (unsupported == null || unsupported.Feature != feature)
                    throw new Exception($"WebGL: expected UnsupportedKernelFeatureException for '{feature}', got " +
                        $"{error.GetType().Name}: {error.Message}");
                Console.WriteLine($"[report] WebGL refuses {feature}: {error.Message.Split('\n')[0]}");
                return null;
            }
            if (error != null)
                throw new Exception($"{accelerator.AcceleratorType}: {feature} failed: {error}");
            return got;
        }

        // --- Shared memory: each thread writes its slot, the group reads its neighbour's slot after the barrier ---
        static void GmSharedNeighbourKernel(ArrayView<int> input, ArrayView<int> output)
        {
            var shared = SharedMemory.Allocate<int>(GmGroup);
            int t = Group.IdxX, g = Grid.GlobalIndex.X;
            shared[t] = input[g];
            Group.Barrier();
            output[g] = shared[(t + 1) % Group.DimX];
        }

        [TestMethod]
        public async Task GroupModel_SharedMemory_ReadsTheNeighbourOrIsRefusedOnWebGL() => await RunTest(async accelerator =>
        {
            int n = GmGroup * GmGroups;
            var input = new int[n];
            for (int i = 0; i < n; i++) input[i] = i * 7 + 3;
            var got = await RunOrExpectWebGLRefusal(accelerator, "SharedMemory.Allocate", async () =>
            {
                using var src = accelerator.Allocate1D(input);
                using var dst = accelerator.Allocate1D<int>(n);
                var k = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(GmSharedNeighbourKernel);
                k(new KernelConfig(GmGroups, GmGroup), src.View, dst.View);
                await accelerator.SynchronizeAsync();
                return await dst.CopyToHostAsync<int>();
            });
            if (got != null)
                for (int i = 0; i < n; i++)
                {
                    int g = i / GmGroup, t = i % GmGroup;
                    int want = input[g * GmGroup + (t + 1) % GmGroup];
                    if (got[i] != want) throw new Exception($"out[{i}] = {got[i]}, expected {want} (the neighbour's shared slot)");
                }
            // one-thread groups: the neighbour is the thread itself, on every backend (WebGL included)
            var single = await RunSingleThreadGroups(accelerator, GmSharedNeighbourKernel, input);
            for (int i = 0; i < n; i++)
                if (single[i] != input[i]) throw new Exception($"one-thread groups: out[{i}] = {single[i]}, expected {input[i]}");
        });

        /// <summary>Launches a two-view kernel in groups of ONE thread (n groups) and returns the output.</summary>
        static async Task<int[]> RunSingleThreadGroups(Accelerator accelerator, Action<ArrayView<int>, ArrayView<int>> kernel, int[] input)
        {
            using var src = accelerator.Allocate1D(input);
            using var dst = accelerator.Allocate1D<int>(input.Length);
            var k = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(kernel);
            k(new KernelConfig(input.Length, 1), src.View, dst.View);
            await accelerator.SynchronizeAsync();
            return await dst.CopyToHostAsync<int>();
        }

        // --- Dynamic shared memory: the same exchange through SharedMemory.GetDynamic ---
        static void GmDynamicSharedNeighbourKernel(ArrayView<int> input, ArrayView<int> output)
        {
            var shared = SharedMemory.GetDynamic<int>();
            int t = Group.IdxX, g = Grid.GlobalIndex.X;
            shared[t] = input[g];
            Group.Barrier();
            output[g] = shared[(t + 1) % Group.DimX];
        }

        [TestMethod]
        public async Task GroupModel_DynamicSharedMemory_ReadsTheNeighbourOrIsRefusedOnWebGL() => await RunTest(async accelerator =>
        {
            int n = GmGroup * GmGroups;
            var input = new int[n];
            for (int i = 0; i < n; i++) input[i] = i * 5 - 11;
            // dynamic shared memory is refused at load on WebGL (a GLSL array needs a constant length), whatever the group
            var got = await RunOrExpectWebGLRefusal(accelerator, "SharedMemory.GetDynamic (dynamic shared memory)", async () =>
            {
                using var src = accelerator.Allocate1D(input);
                using var dst = accelerator.Allocate1D<int>(n);
                var k = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(GmDynamicSharedNeighbourKernel);
                k(new KernelConfig(GmGroups, GmGroup, SharedMemoryConfig.RequestDynamic<int>(GmGroup)), src.View, dst.View);
                await accelerator.SynchronizeAsync();
                return await dst.CopyToHostAsync<int>();
            });
            if (got == null) return;
            for (int i = 0; i < n; i++)
            {
                int g = i / GmGroup, t = i % GmGroup;
                int want = input[g * GmGroup + (t + 1) % GmGroup];
                if (got[i] != want) throw new Exception($"out[{i}] = {got[i]}, expected {want} (the neighbour's dynamic shared slot)");
            }
        });

        // --- A barrier with no shared memory: the values are right on every backend that runs it; WebGL must refuse it,
        //     because its results would be right only by accident (no thread can wait for another) ---
        static void GmBarrierOnlyKernel(ArrayView<int> input, ArrayView<int> output)
        {
            int g = Grid.GlobalIndex.X;
            int v = input[g] * 3;
            Group.Barrier();
            output[g] = v + 1;
        }

        [TestMethod]
        public async Task GroupModel_GroupBarrier_RunsOrIsRefusedOnWebGL() => await RunTest(async accelerator =>
        {
            int n = GmGroup * GmGroups;
            var input = new int[n];
            for (int i = 0; i < n; i++) input[i] = i - 40;
            var got = await RunOrExpectWebGLRefusal(accelerator, "Group.Barrier", async () =>
            {
                using var src = accelerator.Allocate1D(input);
                using var dst = accelerator.Allocate1D<int>(n);
                var k = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(GmBarrierOnlyKernel);
                k(new KernelConfig(GmGroups, GmGroup), src.View, dst.View);
                await accelerator.SynchronizeAsync();
                return await dst.CopyToHostAsync<int>();
            });
            if (got != null)
                for (int i = 0; i < n; i++)
                    if (got[i] != input[i] * 3 + 1) throw new Exception($"out[{i}] = {got[i]}, expected {input[i] * 3 + 1}");
            var single = await RunSingleThreadGroups(accelerator, GmBarrierOnlyKernel, input);
            for (int i = 0; i < n; i++)
                if (single[i] != input[i] * 3 + 1) throw new Exception($"one-thread groups: out[{i}] = {single[i]}, expected {input[i] * 3 + 1}");
        });

        // --- Group.Broadcast: every thread reads the value of the last thread of its group ---
        static void GmBroadcastKernel(ArrayView<int> input, ArrayView<int> output)
        {
            int g = Grid.GlobalIndex.X;
            output[g] = Group.Broadcast(input[g], Group.DimX - 1);
        }

        [TestMethod]
        public async Task GroupModel_GroupBroadcast_ReadsTheLastThreadOrIsRefusedOnWebGL() => await RunTest(async accelerator =>
        {
            int n = GmGroup * GmGroups;
            var input = new int[n];
            for (int i = 0; i < n; i++) input[i] = 1000 + i * 13;
            var got = await RunOrExpectWebGLRefusal(accelerator, "Group.Broadcast", async () =>
            {
                using var src = accelerator.Allocate1D(input);
                using var dst = accelerator.Allocate1D<int>(n);
                var k = accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(GmBroadcastKernel);
                k(new KernelConfig(GmGroups, GmGroup), src.View, dst.View);
                await accelerator.SynchronizeAsync();
                return await dst.CopyToHostAsync<int>();
            });
            if (got != null)
                for (int i = 0; i < n; i++)
                {
                    int want = input[(i / GmGroup) * GmGroup + GmGroup - 1];
                    if (got[i] != want) throw new Exception($"out[{i}] = {got[i]}, expected {want} (the last thread of group {i / GmGroup})");
                }
            var single = await RunSingleThreadGroups(accelerator, GmBroadcastKernel, input);
            for (int i = 0; i < n; i++)
                if (single[i] != input[i]) throw new Exception($"one-thread groups: out[{i}] = {single[i]}, expected {input[i]}");
        });

        // --- An implicitly grouped launch: Grid.GlobalIndex is the kernel's index, and Grid.Idx * Group.Dim + Group.Idx
        //     rebuilds it (WebGL had a 1x1 grid there: Grid.GlobalIndex was 0 in every thread) ---
        static void GmImplicitIndicesKernel(Index1D i, ArrayView<int> globalIndex, ArrayView<int> rebuilt, ArrayView<int> covers)
        {
            globalIndex[i] = Grid.GlobalIndex.X;
            rebuilt[i] = Grid.IdxX * Group.DimX + Group.IdxX;
            covers[i] = Grid.DimX * Group.DimX >= 777 && Group.IdxX < Group.DimX && Grid.IdxX < Grid.DimX ? 1 : 0;
        }

        static void GmImplicitIndices2DKernel(Index2D i, ArrayView<int> globalX, ArrayView<int> globalY, int width)
        {
            globalX[i.Y * width + i.X] = Grid.GlobalIndex.X;
            globalY[i.Y * width + i.X] = Grid.GlobalIndex.Y;
        }

        // Grid.GlobalIndex packed x + 100 y + 10000 z, at the thread's own element
        static void GmImplicitIndices3DKernel(Index3D i, ArrayView<int> packed, int width, int height)
        {
            var g = Grid.GlobalIndex;
            packed[(i.Z * height + i.Y) * width + i.X] = g.X + 100 * g.Y + 10000 * g.Z;
        }

        [TestMethod]
        public async Task GroupModel_ImplicitLaunch_GridGlobalIndexIsTheKernelIndex() => await RunTest(async accelerator =>
        {
            const int n = 777;
            using var a = accelerator.Allocate1D<int>(n);
            using var b = accelerator.Allocate1D<int>(n);
            using var c = accelerator.Allocate1D<int>(n);
            var k = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(GmImplicitIndicesKernel);
            k(n, a.View, b.View, c.View);
            await accelerator.SynchronizeAsync();
            var ga = await a.CopyToHostAsync<int>();
            var gb = await b.CopyToHostAsync<int>();
            var gc = await c.CopyToHostAsync<int>();
            for (int i = 0; i < n; i++)
            {
                if (ga[i] != i) throw new Exception($"Index1D launch: Grid.GlobalIndex.X = {ga[i]} at index {i}");
                if (gb[i] != i) throw new Exception($"Index1D launch: Grid.IdxX * Group.DimX + Group.IdxX = {gb[i]} at index {i}");
                if (gc[i] != 1) throw new Exception($"Index1D launch: the grid does not cover the extent / an index is out of its dimension at {i}");
            }

            const int w = 19, h = 7;
            using var x = accelerator.Allocate1D<int>(w * h);
            using var y = accelerator.Allocate1D<int>(w * h);
            var k2 = accelerator.LoadAutoGroupedStreamKernel<Index2D, ArrayView<int>, ArrayView<int>, int>(GmImplicitIndices2DKernel);
            k2(new Index2D(w, h), x.View, y.View, w);
            await accelerator.SynchronizeAsync();
            var gx = await x.CopyToHostAsync<int>();
            var gy = await y.CopyToHostAsync<int>();
            // 19 wide: not a multiple of any group size, so the grid pads X. The CPU accelerator gave (19, 0) at (0, 1) here
            // until 2026-12-01: its launch loops passed gridLinear * groupSize + threadIdx as the kernel's linear index,
            // which skips the padding only in 1D (CPUAcceleratorTask.UserLinearIndex).
            for (int j = 0; j < h; j++)
                for (int i = 0; i < w; i++)
                    if (gx[j * w + i] != i || gy[j * w + i] != j)
                        throw new Exception($"Index2D launch at ({i}, {j}): Grid.GlobalIndex = ({gx[j * w + i]}, {gy[j * w + i]})");

            const int w3 = 5, h3 = 3, d3 = 4;
            using var p3 = accelerator.Allocate1D<int>(w3 * h3 * d3);
            var k3 = accelerator.LoadAutoGroupedStreamKernel<Index3D, ArrayView<int>, int, int>(GmImplicitIndices3DKernel);
            k3(new Index3D(w3, h3, d3), p3.View, w3, h3);
            await accelerator.SynchronizeAsync();
            var g3 = await p3.CopyToHostAsync<int>();
            for (int z3 = 0; z3 < d3; z3++)
                for (int y3 = 0; y3 < h3; y3++)
                    for (int x3 = 0; x3 < w3; x3++)
                    {
                        int got = g3[(z3 * h3 + y3) * w3 + x3];
                        if (got != x3 + 100 * y3 + 10000 * z3)
                            throw new Exception($"Index3D launch at ({x3}, {y3}, {z3}): Grid.GlobalIndex = ({got % 100}, {got / 100 % 100}, {got / 10000})");
                    }
        });

        // --- A [NoInlining] helper that reads the grid and group indices itself (WebGL's helper generator emitted 0
        //     for all of them), launched with 2D groups in a 2D grid ---
        [MethodImpl(MethodImplOptions.NoInlining)]
        static int GmIndicesInHelper() =>
            Grid.IdxX * 1000000 + Grid.IdxY * 100000 + Group.IdxX * 1000 + Group.IdxY * 100
            + Grid.DimX * 10 + Group.DimY;

        static void GmHelperIndicesKernel(ArrayView<int> output, int cols)
        {
            int col = Grid.IdxX * Group.DimX + Group.IdxX;
            int row = Grid.IdxY * Group.DimY + Group.IdxY;
            output[row * cols + col] = GmIndicesInHelper();
        }

        [TestMethod]
        public async Task GroupModel_HelperReadsGridAndGroupIndices_2DGroups() => await RunTest(async accelerator =>
        {
            const int bx = 8, by = 4, gx = 3, gy = 2;   // 32-thread groups
            int cols = gx * bx, rows = gy * by;
            using var buf = accelerator.Allocate1D<int>(cols * rows);
            var k = accelerator.LoadStreamKernel<ArrayView<int>, int>(GmHelperIndicesKernel);
            k(new KernelConfig(new Index2D(gx, gy), new Index2D(bx, by)), buf.View, cols);
            await accelerator.SynchronizeAsync();
            var got = await buf.CopyToHostAsync<int>();
            for (int row = 0; row < rows; row++)
                for (int col = 0; col < cols; col++)
                {
                    int want = (col / bx) * 1000000 + (row / by) * 100000 + (col % bx) * 1000 + (row % by) * 100 + gx * 10 + by;
                    if (got[row * cols + col] != want)
                        throw new Exception($"({row}, {col}): the helper read {got[row * cols + col]}, expected {want} " +
                            "(Grid.IdxX, Grid.IdxY, Group.IdxX, Group.IdxY, Grid.DimX, Group.DimY packed in decimal digits)");
                }
        });

        // --- The length of a sub view chosen at run time (a phi or select of two sub views of different lengths) ---
        static void GmChosenSubViewLengthKernel(Index1D i, ArrayView<int> data, ArrayView<int> lengths, ArrayView<int> firsts, int which)
        {
            ArrayView<int> v;
            if (which + i > 2)
                v = data.SubView(2, 5);
            else
                v = data.SubView(1, 9);
            lengths[i] = v.IntLength;
            firsts[i] = v[0];
        }

        [TestMethod]
        public async Task GroupModel_ChosenSubView_LengthIsTheChosenViewsLength() => await RunTest(async accelerator =>
        {
            const int n = 6;
            var data = new int[16];
            for (int j = 0; j < data.Length; j++) data[j] = 100 + j;
            using var d = accelerator.Allocate1D(data);
            using var lengths = accelerator.Allocate1D<int>(n);
            using var firsts = accelerator.Allocate1D<int>(n);
            Exception? error = null;
            try
            {
                var k = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(GmChosenSubViewLengthKernel);
                k(n, d.View, lengths.View, firsts.View, 1);
                await accelerator.SynchronizeAsync();
            }
            catch (Exception e) { error = e; }
            if (accelerator.AcceleratorType == AcceleratorType.WebGL)
            {
                // WebGL has no runtime-chosen view (a sub view exists only inside the element address that indexes it)
                if (error is UnsupportedKernelFeatureException) return;
                if (error != null) throw new Exception($"WebGL: expected UnsupportedKernelFeatureException, got {error}");
            }
            else if (error != null) throw new Exception($"{accelerator.AcceleratorType}: {error}");
            var gotLengths = await lengths.CopyToHostAsync<int>();
            var gotFirsts = await firsts.CopyToHostAsync<int>();
            for (int i = 0; i < n; i++)
            {
                bool second = 1 + i > 2;
                int wantLength = second ? 5 : 9, wantFirst = second ? 102 : 101;
                if (gotLengths[i] != wantLength || gotFirsts[i] != wantFirst)
                    throw new Exception($"thread {i}: length {gotLengths[i]}, first element {gotFirsts[i]}; expected {wantLength}, {wantFirst}");
            }
        });

        // --- A view a loop carries, changed on one path only. Its address-space cast stood at the top of the loop, before
        //     the changed view exists: null in the first iteration, later the view of the iteration before (2026-12-23) ---
        static void GmLoopCarriedViewKernel(Index1D i, ArrayView<int> data, ArrayView<int> output, ArrayView<int> steps)
        {
            var v = data;
            int sum = 0;
            for (int k = 0; k < 6; k++)
            {
                sum = sum * 3 + v[0] + v.SubView(1, 2)[1];
                if (((i >> (k % 3)) & 1) == 0)
                {
                    v = v.SubView(1 + (k & 1));
                    steps[i] = k;   // a store keeps the branch: a select of two views has no phi
                }
            }
            output[i] = sum + v.IntLength * 100000 + GmLengthInHelper(v, i) * 10000000;
        }

        // the length of such a view, passed to a function: 0 on Wasm before 5.4.96
        [MethodImpl(MethodImplOptions.NoInlining)]
        static int GmLengthInHelper(ArrayView<int> view, int i)
        {
            int n = 0;
            for (int k = i & 1; k < view.IntLength; k += 2) n++;
            return n;
        }

        [TestMethod]
        public async Task GroupModel_LoopCarriedView_IsTheViewOfThisIteration() => await RunTest(async accelerator =>
        {
            const int n = 32;
            var data = new int[16];
            for (int j = 0; j < data.Length; j++) data[j] = 5 + j * j;
            using var d = accelerator.Allocate1D(data);
            using var output = accelerator.Allocate1D<int>(n);
            using var steps = accelerator.Allocate1D<int>(n);
            Exception? error = null;
            try
            {
                var k = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(GmLoopCarriedViewKernel);
                k(n, d.View, output.View, steps.View);
                await accelerator.SynchronizeAsync();
            }
            catch (Exception e) { error = e; }
            if (error is UnsupportedKernelFeatureException && accelerator.AcceleratorType is AcceleratorType.WebGL) return;   // no runtime-chosen view
            if (error != null) throw new Exception($"{accelerator.AcceleratorType}: {error}");
            var got = await output.CopyToHostAsync<int>();
            for (int i = 0; i < n; i++)
            {
                int first = 0, sum = 0;
                for (int k = 0; k < 6; k++)
                {
                    sum = sum * 3 + data[first] + data[first + 2];
                    if (((i >> (k % 3)) & 1) == 0) first += 1 + (k & 1);
                }
                int length = data.Length - first, want = sum + length * 100000 + (length + 1 - (i & 1)) / 2 * 10000000;
                if (got[i] != want) throw new Exception($"thread {i}: {got[i]}, expected {want}");
            }
        });

        // --- An explicitly grouped kernel's Index1D / Index2D parameter is an ordinary argument: the value the launch
        //     passes (here an extent smaller than the grid), not the thread's index. WebGPU and WebGL bound it to the
        //     thread index (2026-12-01) ---
        static void GmExplicitIndexArgKernel(Index1D extent, ArrayView<int> output)
        {
            int g = Grid.GlobalIndex.X;
            if (g < extent.X)
                output[g] = extent.X * 1000 + g;
        }

        // the same with a plain int first parameter (Wasm read an explicit kernel's int first parameter as the thread index)
        static void GmExplicitIntArgKernel(int extent, ArrayView<int> output)
        {
            int g = Grid.GlobalIndex.X;
            if (g < extent)
                output[g] = extent * 1000 + g;
        }

        static void GmExplicitIndex2DArgKernel(Index2D size, ArrayView<int> output)
        {
            int g = Grid.GlobalIndex.X;
            output[g] = size.X * 1000 + size.Y * 10 + (g & 7);
        }

        [TestMethod]
        public async Task GroupModel_ExplicitLaunch_IndexParameterIsThePassedValue() => await RunTest(async accelerator =>
        {
            int n = GmGroup * 2;   // 64 threads
            const int extent = 50;
            var init = new int[n];
            Array.Fill(init, -1);

            // The same method loaded AUTO-GROUPED first: there the Index1D is the thread's index, so g < extent never holds
            // and nothing is written. The explicit load below must not reuse this shader (the browser backends' shader
            // artifact cache keyed both loads alike until 2026-12-01: ShaderArtifactCache.IsExplicitIndexFirst).
            using var bufImplicit = accelerator.Allocate1D(init);
            var kImplicit = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(GmExplicitIndexArgKernel);
            kImplicit(n, bufImplicit.View);
            await accelerator.SynchronizeAsync();
            var gotImplicit = await bufImplicit.CopyToHostAsync<int>();
            for (int g = 0; g < n; g++)
                if (gotImplicit[g] != -1)
                    throw new Exception($"auto-grouped load: out[{g}] = {gotImplicit[g]}, expected -1 (the index is the thread's own, never below itself)");

            using var buf = accelerator.Allocate1D(init);
            var k = accelerator.LoadStreamKernel<Index1D, ArrayView<int>>(GmExplicitIndexArgKernel);
            k(new KernelConfig(2, GmGroup), new Index1D(extent), buf.View);
            await accelerator.SynchronizeAsync();
            var got = await buf.CopyToHostAsync<int>();
            for (int g = 0; g < n; g++)
            {
                int want = g < extent ? extent * 1000 + g : -1;
                if (got[g] != want)
                    throw new Exception($"Index1D argument: out[{g}] = {got[g]}, expected {want} (the kernel compares the thread with the passed extent {extent})");
            }

            using var bufInt = accelerator.Allocate1D(init);
            var kInt = accelerator.LoadStreamKernel<int, ArrayView<int>>(GmExplicitIntArgKernel);
            kInt(new KernelConfig(2, GmGroup), extent, bufInt.View);
            await accelerator.SynchronizeAsync();
            var gotInt = await bufInt.CopyToHostAsync<int>();
            for (int g = 0; g < n; g++)
            {
                int want = g < extent ? extent * 1000 + g : -1;
                if (gotInt[g] != want)
                    throw new Exception($"int argument: out[{g}] = {gotInt[g]}, expected {want} (the kernel compares the thread with the passed extent {extent})");
            }

            using var buf2 = accelerator.Allocate1D<int>(n);
            var k2 = accelerator.LoadStreamKernel<Index2D, ArrayView<int>>(GmExplicitIndex2DArgKernel);
            k2(new KernelConfig(2, GmGroup), new Index2D(7, 9), buf2.View);
            await accelerator.SynchronizeAsync();
            var got2 = await buf2.CopyToHostAsync<int>();
            for (int g = 0; g < n; g++)
                if (got2[g] != 7090 + (g & 7))
                    throw new Exception($"Index2D argument: out[{g}] = {got2[g]}, expected {7090 + (g & 7)} (the passed (7, 9))");
        });

        public struct GmPair { public int A; public float B; }

        static void GmFirstLongIndex1(LongIndex1D first, ArrayView<int> data) => data[Grid.GlobalIndex.X] = (int)(first.X >> 3) + Group.IdxX;
        static void GmFirstLongIndex2(LongIndex2D first, ArrayView<int> data) => data[Grid.GlobalIndex.X] = (int)(first.X * 100 + first.Y) + Group.IdxX;
        static void GmFirstLongIndex3(LongIndex3D first, ArrayView<int> data) => data[Grid.GlobalIndex.X] = (int)(first.X * 10000 + first.Y * 100 + first.Z) + Group.IdxX;
        static void GmFirstLong(long first, ArrayView<int> data) => data[Grid.GlobalIndex.X] = (int)(first >> 32) + Group.IdxX;
        static void GmFirstFloat(float first, ArrayView<int> data) => data[Grid.GlobalIndex.X] = (int)(first * 4f) + Group.IdxX;
        static void GmFirstDouble(double first, ArrayView<int> data) => data[Grid.GlobalIndex.X] = (int)(first * 4.0) + Group.IdxX;
        static void GmFirstUInt(uint first, ArrayView<int> data) => data[Grid.GlobalIndex.X] = (int)(first >> 28) + Group.IdxX;
        static void GmFirstStruct(GmPair first, ArrayView<int> data) => data[Grid.GlobalIndex.X] = first.A + (int)(first.B * 2f) + Group.IdxX;
        static void GmSecondLongIndex(ArrayView<int> data, LongIndex1D second) => data[Grid.GlobalIndex.X] = (int)(second.X >> 3) + Group.IdxX;

        // The first argument of a grouped kernel can be of any type
        [TestMethod]
        public async Task GroupModel_ExplicitLaunch_FirstArgumentOfAnyType() => await RunTest(async accelerator =>
        {
            const int group = 4, n = 12; var config = new KernelConfig(n / group, group); var wrong = new System.Text.StringBuilder();
            async Task Check(string what, int expected, Action<ArrayView<int>> launch)
            {
                try
                {
                    using var data = accelerator.Allocate1D<int>(n); launch(data.View.AsContiguous()); await accelerator.SynchronizeAsync();
                    var got = await data.CopyToHostAsync<int>();
                    for (int i = 0; i < n; i++) if (got[i] != expected + i % group) { wrong.Append($" {what}: [{i}] = {got[i]}, expected {expected + i % group};"); return; }
                }
                catch (Exception e) { wrong.Append($" {what}: {e.GetType().Name} {e.Message.Split('\n')[0]};"); }
            }
            await Check("LongIndex1D", 5000, data => accelerator.LoadStreamKernel<LongIndex1D, ArrayView<int>>(GmFirstLongIndex1)(config, new LongIndex1D(40000), data));
            if (accelerator.AcceleratorType != AcceleratorType.Wasm) // refused there, with a message
            {
                await Check("LongIndex2D", 709, data => accelerator.LoadStreamKernel<LongIndex2D, ArrayView<int>>(GmFirstLongIndex2)(config, new LongIndex2D(7, 9), data));
                await Check("LongIndex3D", 70911, data => accelerator.LoadStreamKernel<LongIndex3D, ArrayView<int>>(GmFirstLongIndex3)(config, new LongIndex3D(7, 9, 11), data));
            }
            await Check("long", 77, data => accelerator.LoadStreamKernel<long, ArrayView<int>>(GmFirstLong)(config, (77L << 32) + 5, data));
            await Check("float", 9, data => accelerator.LoadStreamKernel<float, ArrayView<int>>(GmFirstFloat)(config, 2.25f, data));
            await Check("double", 9, data => accelerator.LoadStreamKernel<double, ArrayView<int>>(GmFirstDouble)(config, 2.25, data));
            await Check("uint", 13, data => accelerator.LoadStreamKernel<uint, ArrayView<int>>(GmFirstUInt)(config, 0xD0000001u, data));
            await Check("a struct", 105, data => accelerator.LoadStreamKernel<GmPair, ArrayView<int>>(GmFirstStruct)(config, new GmPair { A = 100, B = 2.5f }, data));
            await Check("LongIndex1D as second", 5000, data => accelerator.LoadStreamKernel<ArrayView<int>, LongIndex1D>(GmSecondLongIndex)(config, data, new LongIndex1D(40000)));
            if (wrong.Length > 0) throw new Exception(wrong.ToString());
        });
    }
}
