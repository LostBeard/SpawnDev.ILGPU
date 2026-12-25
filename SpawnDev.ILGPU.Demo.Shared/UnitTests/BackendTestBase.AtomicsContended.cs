using System;
using System.Linq;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Thousands of threads on a few 64-bit elements. WebGPU has no 64-bit atomics and takes one of 59 locks: elements behind them, two elements with one lock (0 and 59), and memory that a thread sees late (Apple's GPUs), show here.
    public abstract partial class BackendTestBase
    {
        const int ContendedThreads = 12000, ContendedCells = 300;
        static readonly int[] ContendedPlaces = { 0, 1, 59, 64, 130, 299 };

        static long ContendedNumber(int i) => i * 1000003L + ((long)(i % 251) << 40);

        // Three threads in four put a number there and take the one before, the others add one
        static void ContendedExchangeAddKernel(Index1D i, ArrayView<long> cells, ArrayView<int> places, ArrayView<long> taken)
        {
            int cell = places[i % places.IntLength];
            if (i / places.IntLength % 4 != 3) taken[i] = Atomic.Exchange(ref cells[cell], ContendedNumber(i));
            else Atomic.Add(ref cells[cell], 0x300000007L);
        }

        static void ContendedExchangeAddDoubleKernel(Index1D i, ArrayView<double> cells, ArrayView<int> places, ArrayView<double> taken)
        {
            int cell = places[i % places.IntLength];
            if (i / places.IntLength % 4 != 3) taken[i] = Atomic.Exchange(ref cells[cell], (double)(i.X * 7 + 1));
            else Atomic.Add(ref cells[cell], 3.0);
        }

        static void ContendedMinMaxKernel(Index1D i, ArrayView<long> least, ArrayView<long> largest, ArrayView<int> places)
        {
            int cell = places[i % places.IntLength];
            long number = ContendedNumber(i.X * 7919 % ContendedThreads);
            Atomic.Min(ref least[cell], number);
            Atomic.Max(ref largest[cell], number);
        }

        // An operation made of compare-exchanges: each thread multiplies by an odd number, and the order does not matter
        static void ContendedCompareExchangeKernel(Index1D i, ArrayView<ulong> products, ArrayView<double> sums, ArrayView<int> places)
        {
            int cell = places[i % places.IntLength];
            ulong current = products[cell], before;
            do { before = current; current = Atomic.CompareExchange(ref products[cell], before, before * (ulong)(2 * i.X + 3)); } while (current != before);
            double sum = sums[cell], last;
            do { last = sum; sum = Atomic.CompareExchange(ref sums[cell], last, last + i.X); } while (sum != last);
        }

        [TestMethod]
        public async Task Atomic_64Bit_CompareExchangeByManyThreads() => await RunEmulatedTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no atomic operations");
            const int n = 1200; string wrong = "";
            using var places = accelerator.Allocate1D(ContendedPlaces);
            using var products = accelerator.Allocate1D(Enumerable.Repeat(1UL, ContendedCells).ToArray()); using var sums = accelerator.Allocate1D(new double[ContendedCells]);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<ulong>, ArrayView<double>, ArrayView<int>>(ContendedCompareExchangeKernel)(n, products.View, sums.View, places.View);
            await accelerator.SynchronizeAsync();
            var product = await products.CopyToHostAsync<ulong>(); var sum = await sums.CopyToHostAsync<double>();
            for (int k = 0; k < ContendedCells; k++)
            {
                int place = Array.IndexOf(ContendedPlaces, k); ulong wantProduct = 1; double wantSum = 0;
                if (place >= 0) for (int i = place; i < n; i += ContendedPlaces.Length) { unchecked { wantProduct *= (ulong)(2 * i + 3); } wantSum += i; }
                if (product[k] != wantProduct || sum[k] != wantSum) wrong += $"element {k}: product {product[k]}, expected {wantProduct}; sum {sum[k]}, expected {wantSum}\n";
            }
            if (wrong != "") throw new Exception("\n" + wrong);
        });

        static void ContendedMaxChainKernel(Index1D i, ArrayView<long> largest, ArrayView<double> least, ArrayView<int> places, ArrayView<long> before, ArrayView<double> beforeDouble)
        {
            int cell = places[i % places.IntLength];
            before[i] = Atomic.Max(ref largest[cell], ContendedNumber(i.X * 7919 % ContendedThreads));
            beforeDouble[i] = Atomic.Min(ref least[cell], (double)(1000000 - i.X * 7919 % ContendedThreads));
        }

        // The numbers that were stored form a chain: each was there when the next larger one came
        [TestMethod]
        public async Task Atomic_64Bit_MaxGivesTheNumberBefore() => await RunEmulatedTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no atomic operations");
            const int n = ContendedThreads; int p = ContendedPlaces.Length; string wrong = "";
            using var places = accelerator.Allocate1D(ContendedPlaces); using var before = accelerator.Allocate1D<long>(n); using var beforeDouble = accelerator.Allocate1D<double>(n);
            using var largest = accelerator.Allocate1D(Enumerable.Repeat(-5L, ContendedCells).ToArray()); using var least = accelerator.Allocate1D(Enumerable.Repeat(1e9, ContendedCells).ToArray());
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<double>, ArrayView<int>, ArrayView<long>, ArrayView<double>>(ContendedMaxChainKernel)(n, largest.View, least.View, places.View, before.View, beforeDouble.View);
            await accelerator.SynchronizeAsync();
            var last = await largest.CopyToHostAsync<long>(); var old = await before.CopyToHostAsync<long>(); var lastDouble = await least.CopyToHostAsync<double>(); var oldDouble = await beforeDouble.CopyToHostAsync<double>();
            for (int place = 0; place < p; place++)
            {
                long have = -5; double haveDouble = 1e9;
                foreach (int i in Enumerable.Range(0, n).Where(i => i % p == place && old[i] < ContendedNumber(i * 7919 % n)).OrderBy(i => ContendedNumber(i * 7919 % n)))
                {
                    if (old[i] != have) { wrong += $"element {ContendedPlaces[place]}: thread {i} found {old[i]}, the number before was {have}\n"; break; }
                    have = ContendedNumber(i * 7919 % n);
                }
                if (last[ContendedPlaces[place]] != have) wrong += $"element {ContendedPlaces[place]} is {last[ContendedPlaces[place]]}, expected {have}\n";
                foreach (int i in Enumerable.Range(0, n).Where(i => i % p == place && oldDouble[i] > 1000000 - i * 7919 % n).OrderByDescending(i => 1000000 - i * 7919 % n))
                {
                    if (oldDouble[i] != haveDouble) { wrong += $"element {ContendedPlaces[place]}: thread {i} found {oldDouble[i]}, the number before was {haveDouble}\n"; break; }
                    haveDouble = 1000000 - i * 7919 % n;
                }
                if (lastDouble[ContendedPlaces[place]] != haveDouble) wrong += $"element {ContendedPlaces[place]} is {lastDouble[ContendedPlaces[place]]}, expected {haveDouble}\n";
            }
            if (wrong != "") throw new Exception("\n" + wrong);
        });

        [TestMethod]
        public async Task Atomic_64Bit_ManyThreadsOnAFewElements() => await RunEmulatedTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no atomic operations");
            const int n = ContendedThreads; int p = ContendedPlaces.Length; string wrong = "";
            using var places = accelerator.Allocate1D(ContendedPlaces);
            var threads = Enumerable.Range(0, n).ToArray();
            for (int round = 0; round < 3; round++)
            {
                // what was taken and what is left are together what was there, was put there and was added
                var start = Enumerable.Range(0, ContendedCells).Select(k => k * 1000L + 5).ToArray();
                using (var cells = accelerator.Allocate1D(start)) using (var taken = accelerator.Allocate1D(new long[n]))
                {
                    accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<long>>(ContendedExchangeAddKernel)(n, cells.View, places.View, taken.View);
                    await accelerator.SynchronizeAsync();
                    var left = await cells.CopyToHostAsync<long>(); var gone = await taken.CopyToHostAsync<long>();
                    for (int k = 0; k < ContendedCells; k++)
                    {
                        int place = Array.IndexOf(ContendedPlaces, k);
                        long have = left[k], want = start[k];
                        if (place >= 0) foreach (int i in threads.Where(i => i % p == place)) { have += gone[i]; want += i / p % 4 != 3 ? ContendedNumber(i) : 0x300000007L; }
                        if (have != want) wrong += $"round {round}, exchange and add of long, element {k}: {have} together, expected {want}\n";
                    }
                }
                var startDouble = start.Select(x => (double)x).ToArray();
                using (var cells = accelerator.Allocate1D(startDouble)) using (var taken = accelerator.Allocate1D(new double[n]))
                {
                    accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<double>, ArrayView<int>, ArrayView<double>>(ContendedExchangeAddDoubleKernel)(n, cells.View, places.View, taken.View);
                    await accelerator.SynchronizeAsync();
                    var left = await cells.CopyToHostAsync<double>(); var gone = await taken.CopyToHostAsync<double>();
                    for (int k = 0; k < ContendedCells; k++)
                    {
                        int place = Array.IndexOf(ContendedPlaces, k);
                        double have = left[k], want = startDouble[k];
                        if (place >= 0) foreach (int i in threads.Where(i => i % p == place)) { have += gone[i]; want += i / p % 4 != 3 ? i * 7 + 1 : 3; }
                        if (have != want) wrong += $"round {round}, exchange and add of double, element {k}: {have} together, expected {want}\n";
                    }
                }
                using (var least = accelerator.Allocate1D(Enumerable.Repeat(long.MaxValue, ContendedCells).ToArray())) using (var largest = accelerator.Allocate1D(Enumerable.Repeat(long.MinValue, ContendedCells).ToArray()))
                {
                    accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<long>, ArrayView<int>>(ContendedMinMaxKernel)(n, least.View, largest.View, places.View);
                    await accelerator.SynchronizeAsync();
                    var low = await least.CopyToHostAsync<long>(); var high = await largest.CopyToHostAsync<long>();
                    for (int k = 0; k < ContendedCells; k++)
                    {
                        int place = Array.IndexOf(ContendedPlaces, k);
                        var numbers = threads.Where(i => i % p == place).Select(i => ContendedNumber(i * 7919 % n)).ToArray();
                        long wantLow = place < 0 ? long.MaxValue : numbers.Min(), wantHigh = place < 0 ? long.MinValue : numbers.Max();
                        if (low[k] != wantLow || high[k] != wantHigh) wrong += $"round {round}, min and max of long, element {k}: {low[k]} and {high[k]}, expected {wantLow} and {wantHigh}\n";
                    }
                }
            }
            if (wrong != "") throw new Exception("\n" + wrong);
        });

        static void LockedPlaces1DKernel(Index1D i, ArrayView<long> data) => Atomic.Exchange(ref data[i], i.X * 3L + 1);
        static void LockedPlaces2DKernel(Index2D i, ArrayView<long> data, int width) => Atomic.Exchange(ref data[i.X + i.Y * width], i.X * 100000L + i.Y + 1);
        static void LockedPlaces3DKernel(Index3D i, ArrayView<long> data, int width, int height) => Atomic.Exchange(ref data[i.X + width * (i.Y + height * i.Z)], (i.X * 1000L + i.Y) * 1000L + i.Z + 1);
        static void LockedPlacesGroupKernel(ArrayView<long> data) =>
            Atomic.Exchange(ref data[Grid.IdxX * Group.DimX + Group.IdxX], (Grid.DimX * 100000L + Grid.IdxX) * 1000L + Group.IdxX);

        // WebGPU sends a launch with locks in portions, and the kernel makes a thread's index of the portion and the place in it: each thread writes who it is
        [TestMethod]
        public async Task Atomic_64Bit_PlacesInALongLaunch() => await RunEmulatedTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no atomic operations");
            var webGpu = accelerator as WebGPUAccelerator;
            // more than 65,535 groups of 64 threads are rows of groups on WebGPU
            int length = webGpu != null ? 65600 * 64 + 5 : 70001, groups = 501, size = 32; Index2D plane = new(300, 201); Index3D box = new(41, 30, 50);
            using var line = accelerator.Allocate1D<long>(length); using var area = accelerator.Allocate1D<long>(plane.Size); using var space = accelerator.Allocate1D<long>(box.Size); using var own = accelerator.Allocate1D<long>(groups * size);
            var one = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>>(LockedPlaces1DKernel);
            var two = accelerator.LoadAutoGroupedStreamKernel<Index2D, ArrayView<long>, int>(LockedPlaces2DKernel);
            var three = accelerator.LoadAutoGroupedStreamKernel<Index3D, ArrayView<long>, int, int>(LockedPlaces3DKernel);
            var grouped = accelerator.LoadStreamKernel<ArrayView<long>>(LockedPlacesGroupKernel);
            void Launch() { one(length, line.View); two(plane, area.View, plane.X); three(box, space.View, box.X, box.Y); grouped(new KernelConfig(groups, size), own.View); }
            async Task Check(string what)
            {
                await accelerator.SynchronizeAsync();
                string wrong = "";
                async Task Compare(string shape, MemoryBuffer1D<long, Stride1D.Dense> buffer, Func<int, long> want)
                {
                    var have = await buffer.CopyToHostAsync<long>();
                    int bad = Enumerable.Range(0, have.Length).Count(k => have[k] != want(k)), first = Enumerable.Range(0, have.Length).FirstOrDefault(k => have[k] != want(k), -1);
                    if (bad > 0) wrong += $"\n{what}, {shape}: {bad} of {have.Length} wrong, the first is element {first}: {have[first]}, expected {want(first)}";
                }
                await Compare("1D", line, k => k * 3L + 1);
                await Compare("2D", area, k => k % plane.X * 100000L + k / plane.X + 1);
                await Compare("3D", space, k => (k % box.X * 1000L + k / box.X % box.Y) * 1000L + k / (box.X * box.Y) + 1);
                await Compare("groups", own, k => (groups * 100000L + k / size) * 1000L + k % size);
                if (wrong != "") throw new Exception(wrong);
                line.View.CopyFromCPU(new long[length]); area.View.CopyFromCPU(new long[plane.Size]); space.View.CopyFromCPU(new long[box.Size]); own.View.CopyFromCPU(new long[groups * size]);
            }
            Launch(); await Check("first launches");
            if (webGpu == null) { Launch(); await Check("second launches"); return; }
            var plan = webGpu.BeginDispatchCapture(); Launch(); webGpu.EndDispatchCapture();
            using (plan)
            {
                await Check("recorded launches");
                for (int round = 1; round <= 2; round++) { await plan.ReplayAsync(); await Check($"replay {round}"); }
                await plan.ReplayTimedAsync(); await Check("timed replay");
            }
        });
    }
}
