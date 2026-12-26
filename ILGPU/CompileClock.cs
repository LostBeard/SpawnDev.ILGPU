using System;
using System.Collections.Generic;
using System.Diagnostics;

namespace ILGPU
{
    /// <summary>Measuring only.</summary>
    public static class CompileClock
    {
        /// <summary>Times by name.</summary>
        public static readonly Dictionary<string, (double Ms, long Bytes, int Count, int Small, int Full)> Times = new();

        /// <summary>Starts.</summary>
        public static (long, long, int, int) Start() => (GC.GetAllocatedBytesForCurrentThread(), Stopwatch.GetTimestamp(), GC.CollectionCount(0), GC.CollectionCount(GC.MaxGeneration));

        /// <summary>Stops.</summary>
        public static void Stop(string name, (long Bytes, long Time, int Small, int Full) start)
        {
            double ms = Stopwatch.GetElapsedTime(start.Time).TotalMilliseconds;
            long bytes = GC.GetAllocatedBytesForCurrentThread() - start.Bytes;
            lock (Times)
            {
                Times.TryGetValue(name, out var t);
                Times[name] = (t.Ms + ms, t.Bytes + bytes, t.Count + 1, t.Small + GC.CollectionCount(0) - start.Small, t.Full + GC.CollectionCount(GC.MaxGeneration) - start.Full);
            }
        }
    }
}
