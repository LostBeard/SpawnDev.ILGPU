using System.Diagnostics;
using ILGPU;
using ILGPU.Runtime;

/// <summary>
/// AcceleratorStream.Flush has to start the work by itself: launch something, flush, let the host sleep for longer than the work takes, and see
/// how long the wait that follows still takes. Work that the driver had kept back would run only then.
/// </summary>
internal static class FlushCheck
{
    static void BusyKernel(Index1D i, ArrayView<float> data, int rounds)
    {
        float x = data[i];
        for (int r = 0; r < rounds; r++) x = x * 0.999f + 0.001f;
        data[i] = x;
    }

    public static async Task<string> Run(Accelerator accelerator)
    {
        const int Launches = 5;
        using var stream = accelerator.CreateStream();
        using var data = accelerator.Allocate1D<float>(1 << 16);
        data.MemSetToZero(stream);
        var kernel = accelerator.LoadAutoGroupedKernel<Index1D, ArrayView<float>, int>(BusyKernel);
        double Milliseconds(Action work) { var w = Stopwatch.StartNew(); work(); return w.Elapsed.TotalMilliseconds; }
        void Launch(int rounds) { for (int l = 0; l < Launches; l++) kernel(stream, (Index1D)data.IntLength, data.View, rounds); }

        // work of 150 to 300 ms on this device: short enough for every watchdog, long enough to tell the two cases apart
        int rounds = 500;
        double all = 0;
        for (; rounds < 200_000_000; rounds *= 2)
        {
            Launch(rounds);
            stream.Synchronize();
            all = Milliseconds(() => { Launch(rounds); stream.Synchronize(); });
            if (all >= 150) break;
        }
        async Task<double> WaitAfterSleep(bool flush)
        {
            Launch(rounds);
            if (flush) stream.Flush();
            await Task.Delay((int)(all * 2) + 100);
            return Milliseconds(stream.Synchronize);
        }
        // the best of three: another program may use the device
        double with = double.MaxValue, without = double.MaxValue, cost = double.MaxValue;
        for (int attempt = 0; attempt < 3; attempt++)
        {
            without = Math.Min(without, await WaitAfterSleep(flush: false));
            with = Math.Min(with, await WaitAfterSleep(flush: true));
        }
        for (int attempt = 0; attempt < 20; attempt++) cost = Math.Min(cost, Milliseconds(stream.Flush) * 1000);
        var report = $"work of {all:F0} ms in {Launches} launches; left to wait for after a sleep: {with:F1} ms with Flush, {without:F1} ms without; an idle Flush takes {cost:F1} us";
        if (all < 100) throw new Exception("the check found no work that is long enough: " + report);
        if (with > all / 4) throw new Exception("Flush did not start the work: " + report);
        return report;
    }
}
