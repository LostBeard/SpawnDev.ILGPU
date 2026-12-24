using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Velocity;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // A switch whose cases all go to the same place, where values from before the switch and from another way in meet. CleanupBlocks (and on Velocity
    // VelocityLowerLoopSwitches) turned the switch into a plain jump and left one argument for each case in the values behind it: the IR verifier refused the method
    // (found by Scripts/ControlFlowTests, FlowKernel700121, 2026-12-24).
    public abstract partial class BackendTestBase
    {
        static int SwitchToOneBlock(int i, ArrayView<int> d)
        {
            int a = d[i & 63], b = d[(i * 7 + 3) & 63], c = i;
            int turns = (b & 3) + 1;
            while (true)
            {
                if (--turns < 0) break;
                c = (c ^ 707422) + b;
                b ^= c << 1;
                int inner = (c & 3) + 1;
                while (inner > 0)
                {
                    inner--;
                    c = (c ^ 7074) + a;
                    a += d[(c + 20) & 63] >> 3;
                    if ((c & 2) != 0) break;
                    a = (a ^ 70742) + c;
                    if ((b & 3) == 0 && (a & 5) != 0) goto Join;
                    b = b * 7 - c;
                }
                switch (c & 7)
                {
                    case 0: goto Join;
                    case 1: goto Join;
                    case 2: goto Join;
                }
            Join:
                c = (c ^ 99) + a;
                a = a * 3 - c;
                if ((c & 24) == 8) break;
                b = (b ^ 17) + c;
            }
            return a ^ b * 5 ^ c * 11;
        }

        // the same over an array, for the expected values
        static int SwitchToOneBlockOnTheHost(int i, int[] d)
        {
            int a = d[i & 63], b = d[(i * 7 + 3) & 63], c = i;
            int turns = (b & 3) + 1;
            while (true)
            {
                if (--turns < 0) break;
                c = (c ^ 707422) + b;
                b ^= c << 1;
                int inner = (c & 3) + 1;
                while (inner > 0)
                {
                    inner--;
                    c = (c ^ 7074) + a;
                    a += d[(c + 20) & 63] >> 3;
                    if ((c & 2) != 0) break;
                    a = (a ^ 70742) + c;
                    if ((b & 3) == 0 && (a & 5) != 0) goto Join;
                    b = b * 7 - c;
                }
                switch (c & 7)
                {
                    case 0: goto Join;
                    case 1: goto Join;
                    case 2: goto Join;
                }
            Join:
                c = (c ^ 99) + a;
                a = a * 3 - c;
                if ((c & 24) == 8) break;
                b = (b ^ 17) + c;
            }
            return a ^ b * 5 ^ c * 11;
        }

        static void SwitchToOneBlockKernel(Index1D i, ArrayView<int> d, ArrayView<int> o) => o[i] = SwitchToOneBlock(i, d);

        static async Task CheckSwitchToOneBlock(Accelerator accelerator, string what)
        {
            const int threads = 500;
            var random = new Random(121);
            var values = Enumerable.Range(0, 64).Select(_ => random.Next(int.MinValue, int.MaxValue)).ToArray();
            using var data = accelerator.Allocate1D(values);
            using var output = accelerator.Allocate1D<int>(threads);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(SwitchToOneBlockKernel)(threads, data.View, output.View);
            await accelerator.SynchronizeAsync();
            var got = await output.CopyToHostAsync<int>();
            for (int i = 0; i < threads; i++)
            {
                int want = SwitchToOneBlockOnTheHost(i, values);
                if (got[i] != want) throw new Exception($"{what}: thread {i} is {got[i]}, expected {want}");
            }
        }

        [TestMethod]
        public async Task SwitchToOneBlock_SameResults() => await RunTest(accelerator => CheckSwitchToOneBlock(accelerator, "as always"));

        [TestMethod]
        public async Task SwitchToOneBlock_PassesTheVerifier()
        {
            if (OperatingSystem.IsBrowser() || BackendName != "Velocity")
                throw new UnsupportedTestException("One lane is enough: the compiler's checks are the same everywhere");
            foreach (var level in new[] { OptimizationLevel.O0, OptimizationLevel.O1, OptimizationLevel.O2 })
            {
                using var context = Context.Create(builder => builder.AllVelocity().Optimize(level).DebugConfig(enableIRVerifier: true));
                for (int i = 0; i < context.GetDevices<VelocityDevice>().Count; i++)
                {
                    using var accelerator = context.CreateVelocityAccelerator(i);
                    await CheckSwitchToOneBlock(accelerator, $"{accelerator.WarpSize} lanes at {level}");
                }
            }
        }
    }
}
