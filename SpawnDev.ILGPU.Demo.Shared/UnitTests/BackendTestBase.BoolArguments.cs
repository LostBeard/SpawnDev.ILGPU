using System;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // A bool argument is one byte between other arguments. CUDA counted it as four in the size of the arguments (a launch with (byte, bool, int)
    // was refused, error 701) and read four bytes where one was declared (a false bool next to a non-zero byte arrived as true). 2026-12-22.
    public abstract partial class BackendTestBase
    {
        static void BoolBetweenArgumentsKernel(Index1D i, ArrayView<int> o, byte a, bool b, bool c, byte d, bool e, short f, bool g, int h) =>
            o[i] = a + (b ? 1000 : 0) + (c ? 2000 : 0) + d * 3 + (e ? 4000 : 0) + f * 10000 + (g ? 8000 : 0) + h + i;

        static void BoolLastArgumentKernel(Index1D i, ArrayView<int> o, int a, byte b, bool c) => o[i] = a + b + (c ? 1000 : 0) + i;

        [MethodImpl(MethodImplOptions.NoInlining)]
        static bool BoolHelper(byte a, bool b, bool c, int d) => b ? d > a : c;

        static void BoolHelperKernel(Index1D i, ArrayView<int> o, ArrayView<int> v)
        {
            bool first = BoolHelper((byte)v[i], (v[i] & 1) != 0, (v[i] & 2) != 0, 200);
            bool second = BoolHelper((byte)(v[i] + 7), !first, first, 100);
            o[i] = (first ? 1 : 0) + (second ? 2 : 0);
        }

        [TestMethod]
        public async Task BoolArguments_BetweenOthers() => await RunTest(async accelerator =>
        {
            const int N = 8;
            using var o = accelerator.Allocate1D<int>(N);
            var between = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, byte, bool, bool, byte, bool, short, bool, int>(BoolBetweenArgumentsKernel);
            var last = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int, byte, bool>(BoolLastArgumentKernel);
            for (int m = 0; m < 16; m++)
            {
                bool b = (m & 1) != 0, c = (m & 2) != 0, e = (m & 4) != 0, g = (m & 8) != 0;
                between(N, o.View.BaseView, 255, b, c, 254, e, -3, g, -1);
                var got = await o.CopyToHostAsync<int>();
                int want = 255 + (b ? 1000 : 0) + (c ? 2000 : 0) + 254 * 3 + (e ? 4000 : 0) - 30000 + (g ? 8000 : 0) - 1;
                for (int i = 0; i < N; i++)
                    if (got[i] != want + i) throw new Exception($"{b} {c} {e} {g} on {BackendName}: element {i} = {got[i]}, expected {want + i}");
                last(N, o.View.BaseView, m, 255, b);
                got = await o.CopyToHostAsync<int>();
                for (int i = 0; i < N; i++)
                    if (got[i] != m + 255 + (b ? 1000 : 0) + i) throw new Exception($"last argument {b} on {BackendName}: element {i} = {got[i]}, expected {m + 255 + (b ? 1000 : 0) + i}");
            }
        });

        [TestMethod]
        public async Task BoolArguments_OfAHelper() => await RunTest(async accelerator =>
        {
            const int N = 256;
            var v = new int[N];
            for (int i = 0; i < N; i++) v[i] = i;
            using var input = accelerator.Allocate1D(v);
            using var o = accelerator.Allocate1D<int>(N);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(BoolHelperKernel)(N, o.View.BaseView, input.View.BaseView);
            var got = await o.CopyToHostAsync<int>();
            for (int i = 0; i < N; i++)
            {
                bool first = BoolHelper((byte)v[i], (v[i] & 1) != 0, (v[i] & 2) != 0, 200), second = BoolHelper((byte)(v[i] + 7), !first, first, 100);
                int want = (first ? 1 : 0) + (second ? 2 : 0);
                if (got[i] != want) throw new Exception($"helper on {BackendName}: element {i} = {got[i]}, expected {want}");
            }
        });
    }
}
