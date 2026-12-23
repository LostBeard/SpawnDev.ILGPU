using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // 2026-10-22 (SpawnDev.Codecs VP8 loop filter, found by Geordi): `int h = level >= 40 ? 2 : (level >= 15 ? 1 : 0);`
    // returned 1 for level 40..63 on CUDA and OpenCL (CPU correct). The if-chain and the sum of two ternaries were right.
    public abstract partial class BackendTestBase
    {
        private static void NestedTernaryKernel(Index1D i, ArrayView<int> levels, ArrayView<int> outNested, ArrayView<int> outIf, ArrayView<int> outSum)
        {
            int level = levels[i];
            int nested = level >= 40 ? 2 : (level >= 15 ? 1 : 0);
            int viaIf = 0;
            if (level >= 15) viaIf = 1;
            if (level >= 40) viaIf = 2;
            int sum = (level >= 40 ? 1 : 0) + (level >= 15 ? 1 : 0);
            outNested[i] = nested;
            outIf[i] = viaIf;
            outSum[i] = sum;
        }

        [TestMethod]
        public async Task NestedTernary_ThresholdChain_MatchesCpuOracle() => await RunTest(async accelerator =>
        {
            // WebGL writes one output element per thread at its own slot; this kernel stores to three buffers (one each): fine.
            const int N = 64;
            var levels = new int[N];
            for (int k = 0; k < N; k++) levels[k] = k;

            using var lvBuf = accelerator.Allocate1D(levels);
            using var nestedBuf = accelerator.Allocate1D(new int[N]);
            using var ifBuf = accelerator.Allocate1D(new int[N]);
            using var sumBuf = accelerator.Allocate1D(new int[N]);

            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(
                NestedTernaryKernel);
            kernel(N, lvBuf.View, nestedBuf.View, ifBuf.View, sumBuf.View);
            await accelerator.SynchronizeAsync();
            var nested = await nestedBuf.CopyToHostAsync<int>();
            var viaIf = await ifBuf.CopyToHostAsync<int>();
            var sum = await sumBuf.CopyToHostAsync<int>();

            for (int k = 0; k < N; k++)
            {
                int want = k >= 40 ? 2 : (k >= 15 ? 1 : 0);
                if (nested[k] != want)
                    throw new Exception($"NestedTernary: nested ternary wrong at level {k}: expected {want}, got {nested[k]} (if-chain gave {viaIf[k]}, sum gave {sum[k]}).");
                if (viaIf[k] != want)
                    throw new Exception($"NestedTernary: if-chain wrong at level {k}: expected {want}, got {viaIf[k]}.");
                if (sum[k] != want)
                    throw new Exception($"NestedTernary: sum of ternaries wrong at level {k}: expected {want}, got {sum[k]}.");
            }
        });

        // 2026-12-23 (SpawnDev.Codecs AV1 loop restoration, found by Anakin and Geordi): the first argument waits on the IL stack while the second one
        // branches. It merges an int with a comparison (`type != 0 ? 1 : 0` is one), and was a bool from there on: a type of 2 became 1.
        private static int PackPending(int a, int b, int c) => a | (b << 8) | (c << 16);
        private static int KindOf(int v) => v & 3;
        private static int TypeOf(int v) => (v >> 2) & 7;

        private static int PendingShape(int shape, int v)
        {
            int kind = KindOf(v), type = TypeOf(v);
            switch (shape)
            {
                case 0: return PackPending(kind == 3 ? type : type != 0 ? 1 : 0, kind == 3 ? 3 : 2, kind);
                case 1: return PackPending(kind != 3 ? (type != 0 ? 1 : 0) : type, kind != 3 ? 2 : 3, kind);
                case 2: return PackPending(kind == 3 ? type : type > 4 ? 1 : 0, kind == 1 ? 9 : kind == 2 ? 5 : 7, type == 2 ? 6 : 4);
                case 3: return PackPending(kind == 0 ? type != 0 ? 1 : 0 : kind == 1 ? type : 5, kind == 3 ? type == 1 ? 1 : 0 : type + 1, kind > 1 ? 3 : 2);
                case 4: return (kind == 3 ? type : type != 0 ? 1 : 0) + (kind == 3 ? 30 : 20) * (type == 2 ? 100 : 1000);
                case 5: return (int)((kind == 2 ? (long)type << 33 : type != 0 ? 1L : 0L) >> (kind == 2 ? 31 : 0)) + (type > 3 ? 100 : 200);
                case 6: return PackPending(kind == 3 && type > 1 ? type : type == 1 || kind == 2 ? 1 : 0, kind == 3 || type == 5 ? 3 : 2, 1);
                case 7: return (type == 6 ? (kind == 1 ? 1 : 0) : kind == 3 ? type : type != 0 ? 1 : 0) + (kind == 3 ? 10 : 20);   // a third comparison joins later
                case 8:
                    bool any = type != 0;
                    int other = any ? 40 : 80;
                    return (kind == 3 ? type : any ? 1 : 0) + (kind == 3 ? 10 : 20) + other;   // a bool variable is the value
                default:
                    int sum = 0;
                    for (int i = 0; i < 3; i++) sum += PackPending(kind == i ? type : type != i ? 1 : 0, kind == i ? 3 : 2, i == 1 ? 5 : 4);
                    return sum;
            }
        }

        private const int PendingShapes = 10, PendingValues = 32;
        private static void PendingTernaryShape0(Index1D i, ArrayView<int> data, ArrayView<int> output) => output[i] = PendingShape(0, data[i]);
        private static void PendingTernaryShape1(Index1D i, ArrayView<int> data, ArrayView<int> output) => output[i] = PendingShape(1, data[i]);
        private static void PendingTernaryShape2(Index1D i, ArrayView<int> data, ArrayView<int> output) => output[i] = PendingShape(2, data[i]);
        private static void PendingTernaryShape3(Index1D i, ArrayView<int> data, ArrayView<int> output) => output[i] = PendingShape(3, data[i]);
        private static void PendingTernaryShape4(Index1D i, ArrayView<int> data, ArrayView<int> output) => output[i] = PendingShape(4, data[i]);
        private static void PendingTernaryShape5(Index1D i, ArrayView<int> data, ArrayView<int> output) => output[i] = PendingShape(5, data[i]);
        private static void PendingTernaryShape6(Index1D i, ArrayView<int> data, ArrayView<int> output) => output[i] = PendingShape(6, data[i]);
        private static void PendingTernaryShape7(Index1D i, ArrayView<int> data, ArrayView<int> output) => output[i] = PendingShape(7, data[i]);
        private static void PendingTernaryShape8(Index1D i, ArrayView<int> data, ArrayView<int> output) => output[i] = PendingShape(8, data[i]);
        private static void PendingTernaryShape9(Index1D i, ArrayView<int> data, ArrayView<int> output) => output[i] = PendingShape(9, data[i]);

        [TestMethod]
        public async Task NestedTernary_WaitingForTheNextArgument_MatchesDotNet() => await RunTest(async accelerator =>
        {
            // more threads than Velocity hands to its host path, so that its own code runs
            const int N = PendingValues * 32;
            var data = new int[N];
            for (int k = 0; k < N; k++) data[k] = k % PendingValues;
            using var dataBuf = accelerator.Allocate1D(data);
            var kernels = new Action<Index1D, ArrayView<int>, ArrayView<int>>[]
            {
                PendingTernaryShape0, PendingTernaryShape1, PendingTernaryShape2, PendingTernaryShape3,
                PendingTernaryShape4, PendingTernaryShape5, PendingTernaryShape6, PendingTernaryShape7,
                PendingTernaryShape8, PendingTernaryShape9,
            };
            var wrong = new System.Collections.Generic.List<string>();
            for (int shape = 0; shape < PendingShapes; shape++)
            {
                using var output = accelerator.Allocate1D(new int[N]);
                var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(kernels[shape]);
                kernel(N, dataBuf.View, output.View);
                await accelerator.SynchronizeAsync();
                var got = await output.CopyToHostAsync<int>();
                for (int k = 0; k < N; k++)
                {
                    int want = PendingShape(shape, data[k]);
                    if (got[k] == want) continue;
                    wrong.Add($"shape {shape}, kind {KindOf(data[k])}, type {TypeOf(data[k])}: 0x{got[k]:X}, not 0x{want:X}");
                    break;
                }
            }
            if (wrong.Count > 0) throw new Exception($"{wrong.Count} of {PendingShapes} shapes wrong: {string.Join("; ", wrong)}");
        });
    }
}
