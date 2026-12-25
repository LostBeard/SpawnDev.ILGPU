using System;
using System.Linq;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.OpenCL;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Accelerator.MeasureLaunches: which kernel is it that takes so long, on the device itself. A graphics card that drives the screen is reset after two seconds in ONE launch (Windows).
    public abstract partial class BackendTestBase
    {
        static void MeasuredLongKernel(Index1D i, ArrayView<float> data, int iterations)
        {
            float x = data[i];
            for (int k = 0; k < iterations; k++) x = x * 0.999f + 0.5f;
            data[i] = x;
        }

        static void MeasuredShortKernel(Index1D i, ArrayView<float> data) => data[i] = data[i] + 1f;

        static void MeasuredGroupKernel(ArrayView<float> data) => data[Grid.GlobalIndex.X] = Group.IdxX;

        static async Task LaunchMeasurementRun(Accelerator accelerator)
        {
            const int n = 4096;
            using var data = accelerator.Allocate1D(new float[n]);
            var longer = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, int>(MeasuredLongKernel);
            var shorter = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>>(MeasuredShortKernel);
            var grouped = accelerator.LoadStreamKernel<ArrayView<float>>(MeasuredGroupKernel);
            // the first launch of a kernel can wait for its pipeline
            longer(n, data.View, 1);
            shorter(n, data.View);
            grouped(new KernelConfig(n / 8, 8), data.View);
            await accelerator.SynchronizeAsync();

            LaunchMeasurement measurement;
            try { measurement = accelerator.MeasureLaunches(); }
            catch (NotSupportedException e) when (accelerator.AcceleratorType is AcceleratorType.WebGL or AcceleratorType.WebGPU) { throw new UnsupportedTestException(e.Message); }
            using (measurement)
            {
                bool refused = false;
                try { accelerator.MeasureLaunches().Dispose(); }
                catch (InvalidOperationException) { refused = true; }
                if (!refused) throw new Exception("a second measurement at the same time was not refused");

                for (int r = 0; r < 3; r++)
                {
                    shorter(n, data.View);
                    longer(n, data.View, 20000);
                    grouped(new KernelConfig(n / 8, 8), data.View);
                }
                shorter(0, data.View);   // no launch
                var report = await measurement.TakeAsync();
                Console.WriteLine($"[LaunchMeasurement] {accelerator.AcceleratorType}: {report}");
                var names = new[] { nameof(MeasuredShortKernel), nameof(MeasuredLongKernel), nameof(MeasuredGroupKernel) };
                if (!report.Launches.Select(l => l.Kernel).SequenceEqual(names.Concat(names).Concat(names)))
                    throw new Exception("launches: " + string.Join(", ", report.Launches));
                foreach (var launch in report.Launches)
                    if (launch.Duration < TimeSpan.Zero || launch.NumThreads < n || launch.Kernel == names[2] && (launch.Group.X != 8 || launch.NumThreads != n)) throw new Exception("launch: " + launch);
                if (report.Longest?.Kernel != names[1] || report.Longest.Duration <= TimeSpan.Zero) throw new Exception("longest: " + report.Longest);
                if (report.Kernels.Count != 3 || report.Kernels[0].Kernel != names[1] || report.Kernels.Any(k => k.Count != 3) || report.Kernels.Sum(k => k.Total.Ticks) != report.Total.Ticks)
                    throw new Exception("kernels: " + report);

                // each launch is in one report
                shorter(n, data.View);
                var next = await measurement.TakeAsync();
                if (next.Launches.Count != 1 || next.Launches[0].Kernel != names[0]) throw new Exception("second report: " + next);
                // more launches than markers are kept, and some that nobody asks for
                for (int r = 0; r < 1500; r++) shorter(n, data.View);
                next = await measurement.TakeAsync();
                if (next.Launches.Count != 1500) throw new Exception($"{next.Launches.Count} of 1500 launches");
                shorter(n, data.View);
            }
            longer(n, data.View, 1);
            await accelerator.SynchronizeAsync();
            using (measurement = accelerator.MeasureLaunches())
            {
                var none = await measurement.TakeAsync();
                if (none.Launches.Count != 0 || none.Longest != null) throw new Exception("not measured, but in the report: " + none);
            }
        }

        [TestMethod(Timeout = 120000)]
        public async Task LaunchMeasurement_TellsWhichLaunchIsLongest() => await RunTest(async accelerator =>
        {
            if (accelerator is not CLAccelerator { Device: CLDevice device })
            {
                await LaunchMeasurementRun(accelerator);
                return;
            }
            bool refused = false;
            try { accelerator.MeasureLaunches().Dispose(); }
            catch (NotSupportedException) { refused = true; }
            if (!refused) throw new Exception("OpenCL measured without Profiling()");
            using var context = Context.Create(builder => builder.OpenCL(other => other.DeviceId == device.DeviceId).Profiling());
            using var profiled = context.GetCLDevices()[0].CreateCLAccelerator(context);
            await LaunchMeasurementRun(profiled);
        });
    }
}
