using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.ILGPU.WebGPU.Backend;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // WebGPU dispatch-plan capture/replay (the browser twin of CUDA graph capture): a capture pass
    // records every dispatch [pipeline, bindGroup, dims] into a JS-side plan; ReplayAsync re-encodes
    // the whole sequence with ONE interop crossing. Guards: recording correctness, scalar-params
    // buffer retention (a replayed dispatch must see ITS scalars, not a pool-recycled overwrite),
    // replay-reads-fresh-input semantics, repeatability, and post-dispose accelerator health.
    public abstract partial class BackendTestBase
    {
        static void PlanScaleKernel(Index1D i, ArrayView<float> src, ArrayView<float> dst)
            => dst[i] = src[i] * 2f;

        static void PlanAddKernel(Index1D i, ArrayView<float> src, ArrayView<float> dst, int addend)
            => dst[i] = src[i] + addend;

        static void PlanSquareKernel(Index1D i, ArrayView<float> src, ArrayView<float> dst)
            => dst[i] = src[i] * src[i];

        static float PlanExpected(float a) { var b = a * 2f; var c = b + 10; return c * c; }

        /// <summary>
        /// Captures a 3-kernel chained sequence (including a scalar-parameter kernel) on WebGPU,
        /// then replays it twice against FRESH input data and verifies outputs match the CPU
        /// reference each time - proving the plan re-executes real compute against current buffer
        /// contents with a single interop crossing. Also verifies the accelerator dispatches
        /// normally after the plan is disposed (retained scalar buffers returned to the pool).
        /// </summary>
        [TestMethod]
        public async Task DispatchPlan_CaptureReplay_MultiKernel_MatchesCPU() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webGpu)
                throw new UnsupportedTestException($"{accelerator.AcceleratorType}: dispatch-plan capture is the WebGPU replay primitive (CUDA has graph capture; Wasm/WebGL batching is separate)");

            const int n = 4096;
            var k1 = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(PlanScaleKernel);
            var k2 = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, int>(PlanAddKernel);
            var k3 = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>>(PlanSquareKernel);

            using var a = accelerator.Allocate1D<float>(n);
            using var b = accelerator.Allocate1D<float>(n);
            using var c = accelerator.Allocate1D<float>(n);
            using var d = accelerator.Allocate1D<float>(n);

            void RunChain()
            {
                k1((Index1D)n, a.View, b.View);
                k2((Index1D)n, b.View, c.View, 10);
                k3((Index1D)n, c.View, d.View);
            }

            float[] MakeInput(int seed)
            {
                var rng = new Random(seed);
                var input = new float[n];
                for (int i = 0; i < n; i++) input[i] = (float)(rng.NextDouble() * 4 - 2);
                return input;
            }

            async Task VerifyOutput(float[] input, string label)
            {
                var got = await d.CopyToHostAsync<float>();
                for (int i = 0; i < n; i++)
                {
                    var expected = PlanExpected(input[i]);
                    if (MathF.Abs(got[i] - expected) > MathF.Abs(expected) * 1e-5f + 1e-4f)
                        throw new Exception($"{label}: mismatch at [{i}]: expected {expected}, got {got[i]}");
                }
            }

            // Capture pass: executes normally AND records.
            var input1 = MakeInput(1);
            a.View.CopyFromCPU(input1);
            var plan = webGpu.BeginDispatchCapture();
            RunChain();
            var sealedPlan = webGpu.EndDispatchCapture();
            await accelerator.SynchronizeAsync();
            if (!ReferenceEquals(plan, sealedPlan)) throw new Exception("EndDispatchCapture returned a different plan");
            if (plan.DispatchCount != 3) throw new Exception($"expected 3 recorded dispatches, got {plan.DispatchCount}");
            await VerifyOutput(input1, "capture pass");

            using (plan)
            {
                // Replay 1: FRESH input written into the captured input buffer; one crossing re-runs the chain.
                var input2 = MakeInput(2);
                a.View.CopyFromCPU(input2);
                var encoded = await plan.ReplayAsync();
                if (encoded != 3) throw new Exception($"replay encoded {encoded} dispatches, expected 3");
                await accelerator.SynchronizeAsync();
                await VerifyOutput(input2, "replay 1");

                // Replay 2: repeatability with a third input.
                var input3 = MakeInput(3);
                a.View.CopyFromCPU(input3);
                await plan.ReplayAsync();
                await accelerator.SynchronizeAsync();
                await VerifyOutput(input3, "replay 2");

                // Replay 3: the captured input refreshed by a KERNEL DISPATCH (not a writeBuffer)
                // with NO sync in between - the video-pipeline pattern (per-frame preprocess into
                // the stable input, then replay). ReplayAsync must flush the accelerator's pending
                // encoder BEFORE its own submit, or the replay reads the PREVIOUS data (the
                // 2026-07-03 stale-replay bug, caught by the DA3 video-path gate).
                var input5 = MakeInput(9);
                var input5Halved = new float[n];
                for (int i = 0; i < n; i++) input5Halved[i] = input5[i] / 2f;
                using (var staging = accelerator.Allocate1D<float>(n))
                {
                    staging.View.CopyFromCPU(input5Halved);
                    k1((Index1D)n, staging.View, a.View);   // a = 2*staging = input5, PENDING in the encoder
                    await plan.ReplayAsync();               // must flush the pending dispatch first
                    await accelerator.SynchronizeAsync();
                    await VerifyOutput(input5, "replay 3 (dispatch-written input, no pre-sync)");
                }

                // Timed replay: per-pass GPU timestamps aggregated by pipeline label. Must stay
                // CORRECT (it re-runs the same dispatches - output must match) and, when the device
                // has 'timestamp-query', report all 3 passes with labels. Skip-quietly when the
                // feature is absent (JSON says so) - correctness is still asserted either way.
                var input4t = MakeInput(5);
                a.View.CopyFromCPU(input4t);
                var timedJson = await plan.ReplayTimedAsync();
                await VerifyOutput(input4t, "timed replay");
                if (webGpu.NativeAccelerator.HasTimestampQuery)
                {
                    // The device HAS the feature - the timed path must fully work, not quietly
                    // report unsupported.
                    if (!timedJson.Contains("\"supported\":true"))
                        throw new Exception($"device has timestamp-query but timed replay reported: {timedJson}");
                    if (!timedJson.Contains("\"passes\":3"))
                        throw new Exception($"timed replay expected 3 passes: {timedJson}");
                    if (!timedJson.Contains("\"kernels\":[") || timedJson.Contains("(unlabeled)"))
                        throw new Exception($"timed replay missing kernel labels (pipeline Label plumbing broke): {timedJson}");
                    // Per-pass rows in plan order (5.4.53): one per pass, each with its label and three positive workgroup counts.
                    using var doc = System.Text.Json.JsonDocument.Parse(timedJson);
                    var rows = doc.RootElement.GetProperty("dispatches");
                    if (rows.GetArrayLength() != 3)
                        throw new Exception($"timed replay expected 3 per-pass rows: {timedJson}");
                    foreach (var row in rows.EnumerateArray())
                    {
                        var wg = row.GetProperty("wg");
                        if (wg.GetArrayLength() != 3 || wg.EnumerateArray().Any(v => v.GetInt32() < 1) || row.GetProperty("label").GetString() == "(unlabeled)")
                            throw new Exception($"timed replay per-pass row malformed: {row}");
                    }
                }
                Console.WriteLine($"[DispatchPlan] timed replay (HasTimestampQuery={webGpu.NativeAccelerator.HasTimestampQuery}): {timedJson}");
            }

            // Post-dispose health: the plan returned its retained scalar buffers; normal dispatch works.
            var input4 = MakeInput(4);
            a.View.CopyFromCPU(input4);
            RunChain();
            await accelerator.SynchronizeAsync();
            await VerifyOutput(input4, "post-dispose direct run");
        });

        static void PlanGroupKernel(ArrayView<int> values, int add)
        {
            int at = Grid.IdxX * Group.DimX + Group.IdxX;
            values[at] = values[at] * 3 + add * Grid.DimX;       // the number that was recorded, also when fewer are launched
        }

        /// <summary>A recorded launch with fewer groups than it was recorded with, none, and all again. The launch beside it keeps its own, and what cannot be changed throws and changes nothing.</summary>
        [TestMethod]
        public async Task DispatchPlan_PatchGroups_LaunchesThatMany() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webGpu)
                throw new UnsupportedTestException($"{accelerator.AcceleratorType}: dispatch-plan capture is WebGPU's");
            const int Size = 64, Groups = 40, n = Size * Groups;
            var grouped = accelerator.LoadStreamKernel<ArrayView<int>, int>(PlanGroupKernel);
            var flat = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int>(PlanCountKernel);
            using var a = accelerator.Allocate1D<int>(n); using var b = accelerator.Allocate1D<int>(n); using var c = accelerator.Allocate1D<int>(n);
            foreach (var buffer in new[] { a, b, c }) buffer.View.CopyFromCPU(new int[n]);
            int[] hostA = new int[n], hostB = new int[n], hostC = new int[n];
            void Host(int[] values, int groups, int add) { for (int i = 0; i < groups * Size; i++) values[i] = values[i] * 3 + add * Groups; }

            var plan = webGpu.BeginDispatchCapture();
            int first = plan.DispatchCount; grouped(new KernelConfig(Groups, Size), a.View, 5);
            int second = plan.DispatchCount; grouped(new KernelConfig(Groups, Size), b.View, 7);
            int copy = plan.DispatchCount; c.View.CopyFrom(accelerator.DefaultStream, a.View);
            webGpu.EndDispatchCapture();
            Host(hostA, Groups, 5); Host(hostB, Groups, 7); hostA.CopyTo(hostC, 0);

            async Task Check(string what)
            {
                await accelerator.SynchronizeAsync();
                foreach (var (name, buffer, host) in new[] { ("a", a, hostA), ("b", b, hostB), ("c", c, hostC) })
                {
                    var got = await buffer.CopyToHostAsync<int>();
                    for (int i = 0; i < n; i++) if (got[i] != host[i]) throw new Exception($"{what}: {name}[{i}] is {got[i]}, not {host[i]}");
                }
            }
            async Task Refused<TError>(Func<Task> change) where TError : Exception
            {
                try { await change(); } catch (TError) { return; }
                throw new Exception($"no {typeof(TError).Name}");
            }
            using (plan)
            {
                await Check("the recording");
                foreach (int groups in new[] { 3, 0, 17, 1, Groups })
                {
                    await plan.PatchGroupsAsync(new[] { first }, new[] { groups });
                    for (int again = 0; again < 2; again++) { await plan.ReplayAsync(); Host(hostA, groups, 5); Host(hostB, Groups, 7); hostA.CopyTo(hostC, 0); }
                    await Check($"{groups} groups");
                }
                await plan.PatchGroupsAsync(new[] { first, second }, new[] { 2, 9 });
                await plan.ReplayAsync(); Host(hostA, 2, 5); Host(hostB, 9, 7); hostA.CopyTo(hostC, 0); await Check("both");
                // a copy among them: neither is changed
                await Refused<ArgumentException>(() => plan.PatchGroupsAsync(new[] { first, copy }, new[] { 30, 30 }));
                await Refused<ArgumentOutOfRangeException>(() => plan.PatchGroupsAsync(new[] { first }, new[] { Groups + 1 }));
                await Refused<ArgumentOutOfRangeException>(() => plan.PatchGroupsAsync(new[] { first }, new[] { -1 }));
                await Refused<ArgumentException>(() => plan.PatchGroupsAsync(new[] { plan.DispatchCount }, new[] { 1 }));
                await Refused<ArgumentException>(() => plan.PatchGroupsAsync(new[] { first, second }, new[] { 1 }));
                await plan.ReplayAsync(); Host(hostA, 2, 5); Host(hostB, 9, 7); hostA.CopyTo(hostC, 0); await Check("after what was refused");
            }
        });

        static void PlanCountKernel(Index1D i, ArrayView<int> values, int add) => values[i] = values[i] * 3 + add;

        /// <summary>
        /// What a replay costs with one compute pass for a run of dispatches (the default) and with a pass for each, in turn, on one plan of 1,024 dispatches of which each needs the
        /// result of the one before. Checks the results, reports the times and does not judge them.
        /// </summary>
        [TestMethod(Timeout = 120000)]
        public async Task DispatchPlan_ReplayInOnePassOrInOnePassEach_SameResult_Report() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webGpu)
                throw new UnsupportedTestException($"{accelerator.AcceleratorType}: dispatch-plan capture is WebGPU's");
            const int n = 64, Dispatches = 1024, Rounds = 12;
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int>(PlanCountKernel);
            using var values = accelerator.Allocate1D<int>(n);
            var expected = new int[n];
            void Host() { for (int d = 0; d < Dispatches; d++) for (int i = 0; i < n; i++) expected[i] = unchecked(expected[i] * 3 + d); }

            values.View.CopyFromCPU(expected);
            webGpu.BeginDispatchCapture();
            for (int d = 0; d < Dispatches; d++) kernel((Index1D)n, values.View, d);
            using var plan = webGpu.EndDispatchCapture();
            Host();
            await accelerator.SynchronizeAsync();

            bool before = WebGPUBackend.BatchSinglePass;
            var encode = new Dictionary<bool, List<double>> { [true] = new(), [false] = new() };
            var whole = new Dictionary<bool, List<double>> { [true] = new(), [false] = new() };
            try
            {
                for (int r = 0; r < 2 * Rounds; r++)
                {
                    bool single = r % 2 == 0;
                    WebGPUBackend.BatchSinglePass = single;
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    int ran = await plan.ReplayAsync();
                    encode[single].Add(sw.Elapsed.TotalMilliseconds);
                    await accelerator.SynchronizeAsync();
                    whole[single].Add(sw.Elapsed.TotalMilliseconds);
                    if (ran != Dispatches) throw new Exception($"{ran} of {Dispatches} dispatches");
                    Host();
                    var got = await values.CopyToHostAsync<int>();
                    for (int i = 0; i < n; i++)
                        if (got[i] != expected[i]) throw new Exception($"round {r} ({(single ? "one pass" : "a pass each")}): [{i}] is {got[i]}, expected {expected[i]}");
                }
            }
            finally { WebGPUBackend.BatchSinglePass = before; }
            // the first round of each is the warm-up
            static string Median(List<double> t) { var s = t.Skip(1).OrderBy(x => x).ToList(); return $"{s[s.Count / 2]:F2} ms ({s[0]:F2} to {s[^1]:F2})"; }
            Console.WriteLine($"[DispatchPlan] replay of {Dispatches} dispatches, median of {Rounds - 1}: one pass: encoded in {Median(encode[true])}, done in {Median(whole[true])}; " +
                $"a pass each: encoded in {Median(encode[false])}, done in {Median(whole[false])}");
        });

        /// <summary>
        /// What a dispatch and what a submission cost: 1,024 dispatches of one group, each of which needs the result of the one before, replayed with a submission after every 1,024 (or as many as a replay puts into one: <see cref="WebGPUBackend.MaxReplayPassesPerSubmit"/>), 32 or 1 of them, in turn. Checks the results,
        /// reports the times and does not judge them.
        /// </summary>
        [TestMethod(Timeout = 120000)]
        public async Task DispatchPlan_ReplayInOneOrManySubmissions_SameResult_Report() => await RunTest(async accelerator =>
        {
            if (accelerator is not WebGPUAccelerator webGpu)
                throw new UnsupportedTestException($"{accelerator.AcceleratorType}: dispatch-plan capture is WebGPU's");
            const int n = 64, Dispatches = 1024, Rounds = 12;
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int>(PlanCountKernel);
            using var values = accelerator.Allocate1D<int>(n);
            var expected = new int[n];
            void Host() { for (int d = 0; d < Dispatches; d++) for (int i = 0; i < n; i++) expected[i] = unchecked(expected[i] * 3 + d); }

            values.View.CopyFromCPU(expected);
            int[] sizes = { Dispatches, 32, 1 };
            var plans = new List<WebGPUDispatchPlan>();
            try
            {
                foreach (int size in sizes)
                {
                    var recording = webGpu.BeginDispatchCapture();
                    plans.Add(recording);
                    for (int d = 0; d < Dispatches; d++)
                    {
                        kernel((Index1D)n, values.View, d);
                        if ((d + 1) % size == 0) recording.MarkSubmitAfterLastDispatch();
                    }
                    webGpu.EndDispatchCapture();
                    Host();
                    await accelerator.SynchronizeAsync();
                }
                var times = sizes.Select(_ => (Host: new List<double>(), Whole: new List<double>())).ToArray();
                for (int r = 0; r < Rounds * sizes.Length; r++)
                {
                    int which = r % sizes.Length;
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    await plans[which].ReplayAsync();
                    times[which].Host.Add(sw.Elapsed.TotalMilliseconds);
                    await accelerator.SynchronizeAsync();
                    times[which].Whole.Add(sw.Elapsed.TotalMilliseconds);
                    Host();
                    var got = await values.CopyToHostAsync<int>();
                    for (int i = 0; i < n; i++)
                        if (got[i] != expected[i]) throw new Exception($"round {r} ({sizes[which]} dispatches a submission): [{i}] is {got[i]}, expected {expected[i]}");
                }
                // the first round of each is the warm-up
                static double Median(List<double> t) { var s = t.Skip(1).OrderBy(x => x).ToList(); return s[s.Count / 2]; }
                for (int k = 0; k < sizes.Length; k++)
                    Console.WriteLine($"[DispatchPlan] {Dispatches} dispatches, {(Dispatches - 1) / Math.Min(sizes[k], Math.Max(1, WebGPUBackend.MaxReplayPassesPerSubmit)) + 1} submissions, median of {Rounds - 1}: handed over in {Median(times[k].Host):F2} ms, done in {Median(times[k].Whole):F2} ms, " +
                        $"{Median(times[k].Whole) * 1000 / Dispatches:F1} us a dispatch");
            }
            finally { foreach (var plan in plans) plan.Dispose(); }
        });
    }
}
