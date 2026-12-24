using System;
using System.Linq;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Loops that are left in several ways, by kernels that read the same buffer behind them. DXC, the compiler behind Chrome's WebGPU on Windows, made an invalid
    // program of such a loop when a flag was set where its counter ends it ("Resource handle should returned by createHandle", Geordi's AV1 parser, 2026-12-24).
    public abstract partial class BackendTestBase
    {
        static int FirstExitTwo(ArrayView<int> x, int a, int n, int s, int c)
        {
            for (int i = 0; i < n; i++)
                if (x[a + i] == s) return x[a + i + 1];
            return x[c];
        }

        static int FirstExitThree(ArrayView<int> x, int a, int n, int s, int c)
        {
            for (int i = 0; i < n; i++)
            {
                if (x[a + i] == s) return x[a + i + 1];
                if (x[a + i] == s + 1) return x[a + i + 2] * 2;
            }
            return x[c];
        }

        // the inner loop's counter leads straight to the next turn of the outer loop, its other exit does not
        static int FirstExitNested(ArrayView<int> x, int a, int n, int s, int c)
        {
            int sum = 0;
            for (int row = 0; row < 3;)
            {
                int at = a + row * n;
                row++;
                for (int i = 0; i < n; i++)
                    if (x[at + i] == s) goto found;
                continue;
            found:
                sum += x[at] + x[c + row];
            }
            return sum;
        }

        static void FirstExitTwoKernel(Index1D t, ArrayView<int> x, ArrayView<int> o, int n, int c)
        {
            int e = FirstExitTwo(x, t, n, t % 7, c);
            if (x[c + 1] > e) e += x[c + 2];
            o[t] = e;
        }

        static void FirstExitThreeKernel(Index1D t, ArrayView<int> x, ArrayView<int> o, int n, int c)
        {
            int e = FirstExitThree(x, t, n, t % 7, c);
            if (x[c + 1] > e) e += x[c + 2];
            o[t] = e;
        }

        static void FirstExitNestedKernel(Index1D t, ArrayView<int> x, ArrayView<int> o, int n, int c)
        {
            int e = FirstExitNested(x, t, n, t % 7, c);
            if (x[c + 1] > e) e += x[c + 2];
            o[t] = e;
        }

        [TestMethod]
        public async Task LoopFirstExit_SeveralExitsAndTheSameBufferBehindThem() => await RunTest(async accelerator =>
        {
            const int threads = 96, n = 6, c = 5;
            var random = new Random(5);
            var x = Enumerable.Range(0, threads + 3 * n + 4).Select(_ => random.Next(0, 30)).ToArray();
            var expected = new int[3][];
            var normal = new int[3];                       // threads whose loop ran to its end: both ways out must occur
            for (int k = 0; k < 3; k++) expected[k] = new int[threads];
            for (int t = 0; t < threads; t++)
            {
                int s = t % 7, two = x[c], three = x[c], nested = 0;
                int at = Array.FindIndex(x, t, n, v => v == s);
                if (at >= 0) two = x[at + 1]; else normal[0]++;
                at = Array.FindIndex(x, t, n, v => v == s || v == s + 1);
                if (at >= 0) three = x[at] == s ? x[at + 1] : x[at + 2] * 2; else normal[1]++;
                for (int row = 0; row < 3; row++)
                    if (Array.IndexOf(x, s, t + row * n, n) >= 0) nested += x[t + row * n] + x[c + row + 1]; else normal[2]++;
                int[] results = [two, three, nested];
                for (int k = 0; k < 3; k++) expected[k][t] = x[c + 1] > results[k] ? results[k] + x[c + 2] : results[k];
            }
            if (normal[0] is 0 or threads || normal[1] is 0 or threads || normal[2] is 0 or 3 * threads)
                throw new Exception($"the data must lead to all exits ({string.Join(", ", normal)})");

            using var input = accelerator.Allocate1D(x);
            using var output = accelerator.Allocate1D<int>(threads);
            Action<Index1D, ArrayView<int>, ArrayView<int>, int, int>[] kernels = [FirstExitTwoKernel, FirstExitThreeKernel, FirstExitNestedKernel];
            for (int k = 0; k < 3; k++)
            {
                accelerator.LoadAutoGroupedStreamKernel(kernels[k])(threads, input.View, output.View, n, c);
                await accelerator.SynchronizeAsync();
                var got = await output.CopyToHostAsync<int>();
                for (int t = 0; t < threads; t++)
                    if (got[t] != expected[k][t]) throw new Exception($"{kernels[k].Method.Name}: thread {t} got {got[t]}, expected {expected[k][t]}");
            }
        });
    }
}
