using System;
using System.Linq;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.ILGPU.WebGPU.Backend;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Arguments with a buffer of their own: a struct, and the dimensions of a view with more than one. A step that is recorded and replayed with
    // another value has to find them (a position in a struct stayed as it was recorded: Tuvok, 2026-12-29), and a cached bind group must not bring
    // those of an earlier launch.
    public abstract partial class BackendTestBase
    {
        public struct PlanStepArgument
        {
            public int Position;
            public float Factor;
            public int Extra;
        }

        static void PlanStepKernel(Index1D i, ArrayView<int> output, PlanStepArgument step, int plain) =>
            output[i] = i + step.Position * 1000 + step.Extra + (int)step.Factor + plain;

        static void PlanPlaneKernel(Index2D i, ArrayView2D<int, Stride2D.DenseY> output, int plain) => output[i] = i.X * 1000 + i.Y + plain;

        static void PlanCheck(int[] got, Func<int, int> expected, string what)
        {
            for (int i = 0; i < got.Length; i++)
                if (got[i] != expected(i)) throw new Exception($"{what}: [{i}] is {got[i]}, not {expected(i)}");
        }

        [TestMethod(Timeout = 60000)]
        public async Task DispatchPlan_StructAndDimensions_AreInTheSnapshots() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webGpu) throw new UnsupportedTestException($"{accelerator.AcceleratorType}: a plan of WebGPU");
            const int n = 256, rows = 13, columns = 29;
            var step = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, PlanStepArgument, int>(PlanStepKernel);
            var plane = accelerator.LoadAutoGroupedStreamKernel<Index2D, ArrayView2D<int, Stride2D.DenseY>, int>(PlanPlaneKernel);
            using var line = accelerator.Allocate1D<int>(n);
            using var area = accelerator.Allocate2DDenseY<int>(new Index2D(rows, columns));

            var plan = webGpu.BeginDispatchCapture();
            plan.CaptureScalarSnapshots = true;
            step(n, line.View, new PlanStepArgument { Position = 41, Factor = 3f, Extra = 500000 }, 7);
            plane(new Index2D(rows, columns), area.View, 9);
            webGpu.EndDispatchCapture();
            await accelerator.SynchronizeAsync();
            using (plan)
            {
                static int[] Ints(byte[] bytes) => Enumerable.Range(0, bytes.Length / 4).Select(i => BitConverter.ToInt32(bytes, i * 4)).ToArray();
                string all = string.Join("; ", plan.ScalarSnapshots.Select(s => $"{s.EntryIndex}: {string.Join(" ", Ints(s.Bytes).Take(8))}"));
                int found = plan.ScalarSnapshots.FindIndex(s => s.EntryIndex == 0 && Ints(s.Bytes) is [41, _, 500000, ..]);
                if (found < 0) throw new Exception($"The struct is in no snapshot: {all}");
                if (!plan.ScalarSnapshots.Any(s => s.EntryIndex == 0 && Ints(s.Bytes).Contains(7))) throw new Exception($"The scalars beside it are in no snapshot: {all}");
                // once as the size of the launch, among the scalars, and once as that of the view, in the buffer that views with more than one dimension have
                if (plan.ScalarSnapshots.Count(s => s.EntryIndex == 1 && Ints(s.Bytes) is var d && d.Contains(rows) && d.Contains(columns)) < 2) throw new Exception($"The dimensions are in no snapshot: {all}");
                if (plan.HostWriteCount != plan.ScalarParamWriteCount) throw new Exception($"{plan.HostWriteCount} writes of the host were counted, {plan.ScalarParamWriteCount} of them for arguments");

                foreach (int position in new[] { 42, 1041 })
                {
                    line.View.MemSetToZero();
                    area.View.BaseView.MemSetToZero();
                    plan.PatchScalarInt(found, 0, position);
                    await plan.ReplayAsync();
                    PlanCheck(await line.CopyToHostAsync<int>(), i => i + position * 1000 + 500000 + 3 + 7, $"replayed at {position}");
                    PlanCheck(await area.View.BaseView.CopyToHostAsync<int>(), i => i / columns * 1000 + i % columns + 9, "replayed plane");
                }
            }
        });

        [TestMethod(Timeout = 60000)]
        public async Task BindGroupCache_StructAndDimensions_AreThoseOfTheLaunch() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator) throw new UnsupportedTestException($"{accelerator.AcceleratorType}: bind groups of WebGPU");
            const int n = 256;
            var step = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, PlanStepArgument, int>(PlanStepKernel);
            var plane = accelerator.LoadAutoGroupedStreamKernel<Index2D, ArrayView2D<int, Stride2D.DenseY>, int>(PlanPlaneKernel);
            using var line = accelerator.Allocate1D<int>(n);
            using var area = accelerator.Allocate1D<int>(n);
            bool before = WebGPUBackend.EnableBindGroupCaching;
            WebGPUBackend.EnableBindGroupCaching = true;
            try
            {
                for (int round = 1; round <= 5; round++)
                {
                    int position = round, columns = round % 2 == 0 ? 8 : 32;
                    step(n, line.View, new PlanStepArgument { Position = position, Factor = 3f, Extra = 500000 }, 7);
                    plane(new Index2D(n / columns, columns), new ArrayView2D<int, Stride2D.DenseY>(area.View.BaseView, new LongIndex2D(n / columns, columns), new Stride2D.DenseY(columns)), 9);
                    await accelerator.SynchronizeAsync();
                    PlanCheck(await line.CopyToHostAsync<int>(), i => i + position * 1000 + 500000 + 3 + 7, $"round {round}");
                    PlanCheck(await area.CopyToHostAsync<int>(), i => i / columns * 1000 + i % columns + 9, $"round {round}, {columns} columns");
                }
            }
            finally { WebGPUBackend.EnableBindGroupCaching = before; }
        });
    }
}
