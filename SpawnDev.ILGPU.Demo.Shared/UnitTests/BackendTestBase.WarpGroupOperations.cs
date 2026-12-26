using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Every warp and group operation against a host model, for every element type, in groups up to the device's limit and in
    // a two-dimensional group (2026-12-23). WebGPU without subgroups runs them through a workgroup array, and until 5.4.96
    // that array had 256 words for any group: a shuffle or a warp broadcast of a 64-bit value was an invalid shader, 64-bit
    // reductions wrote past its end in groups over 128 (64 with Ozaki) threads, and reductions read only the first row of a
    // two-dimensional group. That was so in the desktop backends and Wasm too: their helpers counted warps or threads by Group.DimX.
    // The warp is the device's: the kernels that use it report each thread's warp and lane, and the model uses these.
    public abstract partial class BackendTestBase
    {
        static int WgThread() => Grid.IdxX * (Group.DimX * Group.DimY * Group.DimZ) + Group.LinearIndex;

        static int WgIds(ArrayView<int> ids)
        {
            int g = WgThread();
            ids[g * 3] = Warp.WarpIdx;
            ids[g * 3 + 1] = Warp.LaneIdx;
            ids[g * 3 + 2] = Warp.WarpSize;
            return g;
        }

        static void WgShuffleKernel<T, TOp>(ArrayView<T> input, ArrayView<T> output, ArrayView<int> ids) where T : unmanaged where TOp : struct, IScanReduceOperation<T>
        {
            int g = WgIds(ids), lane = Warp.LaneIdx, warp = Warp.WarpSize;
            T v = input[g];
            output[g * 4] = Warp.Shuffle(v, (lane + 1) % warp);
            output[g * 4 + 1] = Warp.ShuffleXor(v, warp / 2);
            output[g * 4 + 2] = Warp.ShuffleDown(v, 1);
            output[g * 4 + 3] = Warp.ShuffleUp(v, 1);
        }

        static void WgWarpBroadcastKernel<T, TOp>(ArrayView<T> input, ArrayView<T> output, ArrayView<int> ids) where T : unmanaged where TOp : struct, IScanReduceOperation<T>
        {
            int g = WgIds(ids);
            output[g * 3] = Warp.Broadcast(input[g], 0);
            output[g * 3 + 1] = Warp.Broadcast(input[g], 1);
            output[g * 3 + 2] = Warp.Broadcast(input[g], Warp.WarpSize - 1);
        }

        static void WgGroupBroadcastKernel<T, TOp>(ArrayView<T> input, ArrayView<T> output, ArrayView<int> ids) where T : unmanaged where TOp : struct, IScanReduceOperation<T>
        {
            int g = WgThread();
            output[g * 3] = Group.Broadcast(input[g], 0);
            output[g * 3 + 1] = Group.Broadcast(input[g], 1);
            output[g * 3 + 2] = Group.Broadcast(input[g], Group.DimX * Group.DimY - 1);
        }

        static void WgWarpReduceKernel<T, TOp>(ArrayView<T> input, ArrayView<T> output, ArrayView<int> ids) where T : unmanaged where TOp : struct, IScanReduceOperation<T>
        {
            int g = WgIds(ids);
            output[g * 2] = WarpExtensions.AllReduce<T, TOp>(input[g]);
            output[g * 2 + 1] = WarpExtensions.Reduce<T, TOp>(input[g]);
        }

        static void WgGroupReduceKernel<T, TOp>(ArrayView<T> input, ArrayView<T> output, ArrayView<int> ids) where T : unmanaged where TOp : struct, IScanReduceOperation<T>
        {
            int g = WgThread();
            output[g * 2] = GroupExtensions.AllReduce<T, TOp>(input[g]);
            output[g * 2 + 1] = GroupExtensions.Reduce<T, TOp>(input[g]);
        }

        static void WgWarpScanKernel<T, TOp>(ArrayView<T> input, ArrayView<T> output, ArrayView<int> ids) where T : unmanaged where TOp : struct, IScanReduceOperation<T>
        {
            int g = WgIds(ids);
            output[g * 2] = WarpExtensions.InclusiveScan<T, TOp>(input[g]);
            output[g * 2 + 1] = WarpExtensions.ExclusiveScan<T, TOp>(input[g]);
        }

        static void WgGroupScanKernel<T, TOp>(ArrayView<T> input, ArrayView<T> output, ArrayView<int> ids) where T : unmanaged where TOp : struct, IScanReduceOperation<T>
        {
            int g = WgThread();
            output[g * 2] = GroupExtensions.InclusiveScan<T, TOp>(input[g]);
            output[g * 2 + 1] = GroupExtensions.ExclusiveScan<T, TOp>(input[g]);
        }

        /// <summary>An operation no shader language has: it runs through <see cref="Apply"/>.</summary>
        readonly struct WgMultiply : IScanReduceOperation<int>
        {
            public string CLCommand => "";
            public int Identity => 1;
            public int Apply(int first, int second) => first * second;
            public void AtomicApply(ref int target, int value) => throw new NotSupportedException();
        }

        enum WgOp { Shuffle, WarpBroadcast, GroupBroadcast, WarpReduce, GroupReduce, WarpScan, GroupScan }

        /// <summary>What one thread sees: its warp's and its group's values in lane / thread order, and its place in both.</summary>
        readonly record struct WgPlace<T>(T[] Warp, int Lane, T[] Group, int Thread);

        static async Task WgCase<T, TOp>(Accelerator accelerator, WgOp op, Func<int, T> value, List<string> wrong, List<string> ran)
            where T : unmanaged where TOp : struct, IScanReduceOperation<T>
        {
            TOp apply = default;
            T Fold(ReadOnlySpan<T> v) { T r = apply.Identity; foreach (var x in v) r = apply.Apply(r, x); return r; }
            Action<ArrayView<T>, ArrayView<T>, ArrayView<int>> kernel = op switch
            {
                WgOp.Shuffle => WgShuffleKernel<T, TOp>,
                WgOp.WarpBroadcast => WgWarpBroadcastKernel<T, TOp>,
                WgOp.GroupBroadcast => WgGroupBroadcastKernel<T, TOp>,
                WgOp.WarpReduce => WgWarpReduceKernel<T, TOp>,
                WgOp.GroupReduce => WgGroupReduceKernel<T, TOp>,
                WgOp.WarpScan => WgWarpScanKernel<T, TOp>,
                _ => WgGroupScanKernel<T, TOp>,
            };
            // null: the operation defines no value for this thread
            (string Name, Func<WgPlace<T>, T?> Want)[] outputs = op switch
            {
                WgOp.Shuffle => new (string, Func<WgPlace<T>, T?>)[]
                {
                    ("Shuffle", p => p.Warp[(p.Lane + 1) % p.Warp.Length]),
                    ("ShuffleXor", p => p.Warp[p.Lane ^ (p.Warp.Length / 2)]),
                    ("ShuffleDown", p => p.Lane + 1 < p.Warp.Length ? p.Warp[p.Lane + 1] : null),
                    ("ShuffleUp", p => p.Lane > 0 ? p.Warp[p.Lane - 1] : null),
                },
                WgOp.WarpBroadcast => new (string, Func<WgPlace<T>, T?>)[] { ("Warp.Broadcast(0)", p => p.Warp[0]), ("Warp.Broadcast(1)", p => p.Warp[1]), ("Warp.Broadcast(last)", p => p.Warp[^1]) },
                WgOp.GroupBroadcast => new (string, Func<WgPlace<T>, T?>)[] { ("Group.Broadcast(0)", p => p.Group[0]), ("Group.Broadcast(1)", p => p.Group[1]), ("Group.Broadcast(last)", p => p.Group[^1]) },
                WgOp.WarpReduce => new (string, Func<WgPlace<T>, T?>)[] { ("Warp.AllReduce", p => Fold(p.Warp)), ("Warp.Reduce", p => p.Lane == 0 ? Fold(p.Warp) : null) },
                WgOp.GroupReduce => new (string, Func<WgPlace<T>, T?>)[] { ("Group.AllReduce", p => Fold(p.Group)), ("Group.Reduce", p => p.Thread == 0 ? Fold(p.Group) : null) },
                WgOp.WarpScan => new (string, Func<WgPlace<T>, T?>)[]
                {
                    ("Warp.InclusiveScan", p => Fold(p.Warp.AsSpan(0, p.Lane + 1))), ("Warp.ExclusiveScan", p => Fold(p.Warp.AsSpan(0, p.Lane))),
                },
                _ => new (string, Func<WgPlace<T>, T?>)[]
                {
                    ("Group.InclusiveScan", p => Fold(p.Group.AsSpan(0, p.Thread + 1))), ("Group.ExclusiveScan", p => Fold(p.Group.AsSpan(0, p.Thread))),
                },
            };
            bool usesWarp = op is WgOp.Shuffle or WgOp.WarpBroadcast or WgOp.WarpReduce or WgOp.WarpScan;
            var shapes = new List<Index3D> { new(32, 1, 1), new(64, 1, 1), new(128, 1, 1), new(256, 1, 1), new(8, 8, 1) };
            // the last warp of these groups is not full. How a browser's or OpenCL's subgroups divide such a group is not defined.
            if (op is WgOp.GroupReduce or WgOp.GroupScan or WgOp.GroupBroadcast ||
                op is WgOp.WarpReduce or WgOp.WarpScan && accelerator.AcceleratorType is AcceleratorType.Cuda or AcceleratorType.CPU or AcceleratorType.Velocity)
                shapes.AddRange(new Index3D[] { new(100, 1, 1), new(20, 1, 1), new(7, 3, 1), new(3, 1, 1) });
            // OpenCL drivers for processors allow large groups. Our own functions have shared memory for 1024 threads at a time
            if (op is WgOp.GroupReduce or WgOp.GroupScan && default(TOp) is WgMultiply && accelerator.AcceleratorType == AcceleratorType.OpenCL) shapes.Add(new(2500, 1, 1));
            // on Velocity MaxNumThreadsPerGroup is the size it prefers, not its limit
            int limit = accelerator.AcceleratorType == AcceleratorType.Velocity ? accelerator.MaxGroupSize.X : accelerator.MaxNumThreadsPerGroup;
            foreach (var shape in shapes)
            {
                int size = shape.Size, groups = 3, n = groups * size;
                if (size > limit || shape.X > accelerator.MaxGroupSize.X || shape.Y > accelerator.MaxGroupSize.Y) continue;
                string what = $"{typeof(TOp).Name}, group {shape.X}x{shape.Y}";
                try
                {
                    var data = new T[n];
                    for (int i = 0; i < n; i++) data[i] = value(i);
                    using var input = accelerator.Allocate1D(data);
                    using var output = accelerator.Allocate1D<T>(n * outputs.Length);
                    using var ids = accelerator.Allocate1D<int>(n * 3);
                    output.MemSetToZero();
                    ids.MemSetToZero();
                    accelerator.LoadStreamKernel(kernel)(new KernelConfig(new Index3D(groups, 1, 1), shape), input.View, output.View, ids.View);
                    await accelerator.SynchronizeAsync();
                    var got = await output.CopyToHostAsync<T>();
                    var at = await ids.CopyToHostAsync<int>();
                    ran.Add(what);
                    for (int group = 0; group < groups; group++)
                    {
                        var members = data.AsSpan(group * size, size).ToArray();
                        var warps = new Dictionary<int, T[]>();
                        for (int t = 0; usesWarp && t < size; t++)
                        {
                            int i = (group * size + t) * 3;
                            int lanes = Math.Min(at[i + 2], size - at[i] * at[i + 2]);
                            if (at[i + 2] < 2 || lanes < 1 || at[i + 1] >= lanes) throw new Exception($"warp {at[i]} of {at[i + 2]} threads has a lane {at[i + 1]}");
                            if (!warps.TryGetValue(at[i], out var warp)) warps.Add(at[i], warp = new T[lanes]);
                            warp[at[i + 1]] = members[t];
                        }
                        for (int o = 0; o < outputs.Length; o++)
                            for (int t = 0; t < size; t++)
                            {
                                int g = group * size + t;
                                var want = outputs[o].Want(usesWarp ? new(warps[at[g * 3]], at[g * 3 + 1], members, t) : new(Array.Empty<T>(), 0, members, t));
                                if (want is not T w || got[g * outputs.Length + o].Equals(w)) continue;
                                wrong.Add($"{outputs[o].Name} {what}{(usesWarp ? $" (warp {at[g * 3 + 2]})" : "")}: group {group} thread {t} is {got[g * outputs.Length + o]}, expected {w}");
                                break;
                            }
                    }
                }
                catch (Exception e) { wrong.Add($"{op} {what}: {e.GetType().Name}: {e.Message.Split('\n')[0]}{(e.InnerException is { } inner ? $" <- {inner.GetType().Name}: {inner.Message.Split('\n')[0]}" : "")}"); }
            }
        }

        async Task WgAllTypes(Accelerator accelerator, WgOp op)
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no communication between threads");
            if (accelerator is global::ILGPU.Runtime.OpenCL.CLAccelerator cl)
            {
                if (op == WgOp.Shuffle && !accelerator.SupportsWarpShuffle()) throw new UnsupportedTestException("the OpenCL device has no subgroup shuffle");
                if (op is WgOp.WarpBroadcast or WgOp.WarpReduce or WgOp.WarpScan && !cl.Capabilities.SubGroups) throw new UnsupportedTestException("the OpenCL device has no subgroups");
            }
            var wrong = new List<string>();
            var ran = new List<string>();
            // sums stay exact in every type: integers in float, double and Half, wrap-around in the integer types
            Func<int, int> i32 = i => i * 7919 % 100003 - 50000;
            Func<int, uint> u32 = i => 0x7FFFFF00u + (uint)(i * 40503 % 1021);
            Func<int, long> i64 = i => (i * 7919 % 1009 - 500) * 0x1_2345_6789L;
            Func<int, ulong> u64 = i => 0x7FFF_FFFF_FFFF_0000UL + (ulong)(i * 7919 % 1009) * 0x1_0101UL;
            Func<int, float> f32 = i => i * 7919 % 10007 - 5000;
            Func<int, double> f64 = i => (i * 7919 % 10007 - 5000) * 65537.0 + 0.5;
            Func<int, global::ILGPU.Half> f16 = i => (global::ILGPU.Half)(float)(i * 5 % 7);
            await WgCase<int, AddInt32>(accelerator, op, i32, wrong, ran);
            await WgCase<uint, MaxUInt32>(accelerator, op, u32, wrong, ran);
            await WgCase<long, AddInt64>(accelerator, op, i64, wrong, ran);
            await WgCase<ulong, MaxUInt64>(accelerator, op, u64, wrong, ran);
            await WgCase<float, AddFloat>(accelerator, op, f32, wrong, ran);
            await WgCase<double, AddDouble>(accelerator, op, f64, wrong, ran);
            await WgCase<global::ILGPU.Half, AddHalf>(accelerator, op, f16, wrong, ran);
            if (op is WgOp.WarpReduce or WgOp.GroupReduce)
            {
                await WgCase<int, MinInt32>(accelerator, op, i32, wrong, ran);
                await WgCase<uint, MinUInt32>(accelerator, op, u32, wrong, ran);
                await WgCase<long, MaxInt64>(accelerator, op, i64, wrong, ran);
                await WgCase<long, MinInt64>(accelerator, op, i64, wrong, ran);
                await WgCase<double, MaxDouble>(accelerator, op, f64, wrong, ran);
                await WgCase<double, MinDouble>(accelerator, op, f64, wrong, ran);
                // all on one side of 0: a thread that is not there must not count as 0
                await WgCase<int, MinInt32>(accelerator, op, i => 5 + i * 7919 % 1009, wrong, ran);
                await WgCase<int, MaxInt32>(accelerator, op, i => -5 - i * 7919 % 1009, wrong, ran);
                await WgCase<ulong, MinUInt64>(accelerator, op, u64, wrong, ran);
                await WgCase<float, MinFloat>(accelerator, op, i => 5 + i * 7919 % 1009, wrong, ran);
                await WgCase<float, MaxFloat>(accelerator, op, i => -5 - i * 7919 % 1009, wrong, ran);
            }
            if (op >= WgOp.WarpReduce)
                await WgCase<int, WgMultiply>(accelerator, op, i => i * 2 + 1, wrong, ran);
            if (wrong.Count > 0) throw new Exception($"{wrong.Count} wrong, {ran.Count} launches ran:\n" + string.Join("\n", wrong));
            if (ran.Count == 0) throw new Exception("nothing ran");
        }

        [TestMethod]
        public async Task WarpGroupOperations_Shuffle() => await RunTest(async accelerator => await WgAllTypes(accelerator, WgOp.Shuffle));

        [TestMethod]
        public async Task WarpGroupOperations_WarpBroadcast() => await RunTest(async accelerator => await WgAllTypes(accelerator, WgOp.WarpBroadcast));

        [TestMethod]
        public async Task WarpGroupOperations_GroupBroadcast() => await RunTest(async accelerator => await WgAllTypes(accelerator, WgOp.GroupBroadcast));

        [TestMethod]
        public async Task WarpGroupOperations_WarpReduce() => await RunTest(async accelerator => await WgAllTypes(accelerator, WgOp.WarpReduce));

        [TestMethod]
        public async Task WarpGroupOperations_GroupReduce() => await RunTest(async accelerator => await WgAllTypes(accelerator, WgOp.GroupReduce));

        [TestMethod]
        public async Task WarpGroupOperations_WarpScan() => await RunTest(async accelerator => await WgAllTypes(accelerator, WgOp.WarpScan));

        [TestMethod]
        public async Task WarpGroupOperations_GroupScan() => await RunTest(async accelerator => await WgAllTypes(accelerator, WgOp.GroupScan));

        // --- the same operation again and again: a slot of the shared memory must not be written for the next round while a thread still reads it.
        const int WgRounds = 100;

        // One operation in a kernel: the choice is made when it is compiled.
        static void WgRoundsKernel(ArrayView<int> wrong, SpecializedValue<int> op) => WgRoundsBody(wrong, op.Value);

        // All of them in one kernel, chosen again in each round.
        static void WgRoundsChosenKernel(ArrayView<int> wrong, int op) => WgRoundsBody(wrong, op);

        static void WgRoundsBody(ArrayView<int> wrong, int op)
        {
            int size = Group.Dimension.Size, t = Group.LinearIndex, g = Grid.IdxX * size + t, bad = 0, first = -1;
            int lane = Warp.LaneIdx, lanes = op < 4 ? 0 : WarpExtensions.AllReduce<int, AddInt32>(1);
            for (int round = 0; round < WgRounds; round++)
            {
                int got, want;
                if (op == 0) { got = GroupExtensions.AllReduce<int, AddInt32>(t + round); want = size * (size - 1) / 2 + size * round; }
                else if (op == 1) { got = Group.Broadcast(t * 1000 + round, 5); want = 5000 + round; }
                else if (op == 2) { got = GroupExtensions.InclusiveScan<int, AddInt32>(t + round); want = t * (t + 1) / 2 + (t + 1) * round; }
                else if (op == 3) { got = GroupExtensions.ExclusiveScan<int, AddInt32>(t + round); want = t * (t - 1) / 2 + t * round; }
                else if (op == 4) { got = WarpExtensions.AllReduce<int, AddInt32>(lane + round); want = lanes * (lanes - 1) / 2 + lanes * round; }
                else if (op == 5) { got = WarpExtensions.InclusiveScan<int, AddInt32>(lane + round); want = lane * (lane + 1) / 2 + (lane + 1) * round; }
                else { got = WarpExtensions.ExclusiveScan<int, AddInt32>(lane + round); want = lane * (lane - 1) / 2 + lane * round; }
                if (got != want) { bad++; if (first < 0) first = round; }
            }
            wrong[g * 2] = bad; wrong[g * 2 + 1] = first;
        }

        static async Task WgRoundsCase(Accelerator accelerator, string name, int op, bool chosen)
        {
            const int groups = 4; string wrong = "";
            int limit = accelerator.AcceleratorType switch { AcceleratorType.CPU or AcceleratorType.Wasm => 32, AcceleratorType.Velocity => 256, _ => accelerator.MaxNumThreadsPerGroup };
            foreach (int size in new[] { 32, 100, 256, 1024 })
            {
                if (size > limit || size > accelerator.MaxGroupSize.X) continue;
                using var bad = accelerator.Allocate1D<int>(groups * size * 2);
                if (chosen) accelerator.LoadStreamKernel<ArrayView<int>, int>(WgRoundsChosenKernel)(new KernelConfig(groups, size), bad.View, op);
                else accelerator.LoadStreamKernel<ArrayView<int>, SpecializedValue<int>>(WgRoundsKernel)(new KernelConfig(groups, size), bad.View, new SpecializedValue<int>(op));
                await accelerator.SynchronizeAsync();
                var b = await bad.CopyToHostAsync<int>();
                int threads = Enumerable.Range(0, groups * size).Count(g => b[g * 2] != 0), at = Enumerable.Range(0, groups * size).FirstOrDefault(g => b[g * 2] != 0);
                if (threads > 0) wrong += $" {name}, group of {size}: {threads} threads saw a wrong value, thread {at} in {b[at * 2]} of {WgRounds} rounds, first in round {b[at * 2 + 1]};";
            }
            if (wrong != "") throw new Exception(wrong);
        }

        // Each warp has another number of rounds, and every third warp none: the operations of a warp are its own business.
        static void WgSomeWarpsKernel(ArrayView<int> wrong)
        {
            int g = Grid.IdxX * Group.Dimension.Size + Group.LinearIndex, lane = Warp.LaneIdx, bad = 0;
            wrong[g] = -1;
            if (Warp.WarpIdx % 3 == 1) return;
            int lanes = WarpExtensions.AllReduce<int, AddInt32>(1);
            for (int round = 0; round <= Warp.WarpIdx; round++)
            {
                if (WarpExtensions.AllReduce<int, AddInt32>(lane + round) != lanes * (lanes - 1) / 2 + lanes * round) bad += 1;
                if (WarpExtensions.InclusiveScan<int, AddInt32>(lane + round) != lane * (lane + 1) / 2 + (lane + 1) * round) bad += 100;
                if (WarpExtensions.ExclusiveScan<int, AddInt32>(lane + round) != lane * (lane - 1) / 2 + lane * round) bad += 10000;
                int most = WarpExtensions.Reduce<int, MaxInt32>(lane * 3 + round);
                if (lane == 0 && most != (lanes - 1) * 3 + round) bad += 1000000;
            }
            wrong[g] = bad;
        }

        /// <summary>Reductions and scans of a warp while other warps of the group do something else.</summary>
        [TestMethod]
        public async Task WarpGroupOperations_SomeWarpsOnly() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no communication between threads");
            if (accelerator is SpawnDev.ILGPU.WebGPU.WebGPUAccelerator { Backend.HasSubgroups: false }) throw new UnsupportedTestException("WebGPU without subgroups has barriers of the whole group only");
            const int groups = 3; string wrong = "";
            int limit = accelerator.AcceleratorType switch { AcceleratorType.CPU or AcceleratorType.Wasm => 32, _ => 256 };
            foreach (int size in new[] { 32, 100, 256 })
            {
                if (size > limit || size > accelerator.MaxGroupSize.X) continue;
                using var bad = accelerator.Allocate1D<int>(groups * size);
                accelerator.LoadStreamKernel<ArrayView<int>>(WgSomeWarpsKernel)(new KernelConfig(groups, size), bad.View);
                await accelerator.SynchronizeAsync();
                var b = await bad.CopyToHostAsync<int>();
                int at = System.Array.FindIndex(b, x => x > 0), idle = b.Count(x => x < 0);
                if (at >= 0) wrong += $" group of {size}: thread {at} has {b[at]} (AllReduce + 100 InclusiveScan + 10000 ExclusiveScan + 1000000 Reduce);";
                if (idle == b.Length || (idle == 0 && size > accelerator.WarpSize)) wrong += $" group of {size}: {idle} of {b.Length} threads were idle;";
            }
            if (wrong != "") throw new Exception(wrong);
        });

        async Task WgRoundsTest(string name, int op) => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no communication between threads");
            await WgRoundsCase(accelerator, name, op, false);
        });

        [TestMethod]
        public async Task WarpGroupOperations_ChosenInALoop() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no communication between threads");
            string[] names = { "AllReduce", "Broadcast", "InclusiveScan", "ExclusiveScan", "AllReduce of a warp", "InclusiveScan of a warp", "ExclusiveScan of a warp" };
            for (int op = 0; op < names.Length; op++) await WgRoundsCase(accelerator, names[op], op, true);
        });

        static int WgSizeValue(int group, int thread) => (group * 5 + thread * 7) % 11 - 3;

        const int WgSizeResults = 14;

        static void WgSizesKernel(ArrayView<int> o)
        {
            int t = Group.IdxX, at = Grid.GlobalIndex.X * WgSizeResults, v = WgSizeValue(Grid.IdxX, t);
            o[at] = GroupExtensions.InclusiveScanWithBoundaries<int, AddInt32>(v, out var inclusive);
            o[at + 1] = inclusive.LeftBoundary; o[at + 2] = inclusive.RightBoundary;
            o[at + 3] = GroupExtensions.ExclusiveScanWithBoundaries<int, AddInt32>(v, out var exclusive);
            o[at + 4] = GroupExtensions.ExclusiveScanNextIteration<int, AddInt32>(100, exclusive.RightBoundary, v);
            o[at + 5] = GroupExtensions.AllReduce<int, AddInt32>(v);
            o[at + 6] = GroupExtensions.AllReduce<int, MinInt32>(v);
            o[at + 7] = GroupExtensions.InclusiveScan<int, MaxInt32>(v);
            o[at + 8] = GroupExtensions.ExclusiveScanWithTotal<int, MaxInt32>(v, out int largest);
            o[at + 9] = largest;
            // Rounds that carry the total: each thread's value is another one in each round
            int left = 1000, last = 0;
            for (int round = 0; round < 3; round++)
            {
                last = left + GroupExtensions.ExclusiveScanWithTotal<int, AddInt32>(v * (round + 1) + round, out int total);
                left += total;
            }
            o[at + 10] = last; o[at + 11] = left;
            o[at + 12] = (int)(GroupExtensions.ExclusiveScanWithTotal<long, AddInt64>(v * 0x1_0000_0001L, out long wide) >> 32) + (int)(wide >> 32) * 1000;
            o[at + 13] = exclusive.LeftBoundary;
        }

        // Groups smaller than a warp or a block of the shared memory algorithms, and with a last one that is not full
        [TestMethod]
        public async Task WarpGroupOperations_GroupsOfManySizes() => await WgSizesTest(3, 15, 16, 17, 31, 33, 47, 48, 100);

        // PoCL cannot run it: its compiler leaves out a function of its own for such groups
        [TestMethod]
        public async Task WarpGroupOperations_GroupsOfOneAndTwoThreads() => await WgSizesTest(1, 2);

        async Task WgSizesTest(params int[] sizes) => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no communication between threads");
            const int groups = 3;
            int limit = accelerator.AcceleratorType is AcceleratorType.CPU or AcceleratorType.Wasm ? 32 : 256;
            foreach (int size in sizes)
            {
                if (size > limit || size > accelerator.MaxNumThreadsPerGroup) continue;
                using var o = accelerator.Allocate1D<int>(groups * size * WgSizeResults);
                var kernel = accelerator.LoadStreamKernel<ArrayView<int>>(WgSizesKernel);
                kernel(new KernelConfig(groups, size), o.View); await accelerator.SynchronizeAsync();
                var got = await o.CopyToHostAsync<int>();
                for (int g = 0; g < groups; g++)
                {
                    var v = Enumerable.Range(0, size).Select(t => WgSizeValue(g, t)).ToArray(); int sum = v.Sum();
                    for (int t = 0; t < size; t++)
                    {
                        int before = v.Take(t).Sum();
                        long wide = before * 0x1_0000_0001L, all = sum * 0x1_0000_0001L;
                        var want = new[] { before + v[t], v[0], sum, before, 100 + sum, sum, v.Min(), v.Take(t + 1).Max(), t == 0 ? int.MinValue : v.Take(t).Max(), v.Max(),
                            1000 + sum * 3 + size + before * 3 + t * 2, 1000 + sum * 6 + size * 3, (int)(wide >> 32) + (int)(all >> 32) * 1000, v[0] };
                        for (int k = 0; k < WgSizeResults; k++)
                            if (got[(g * size + t) * WgSizeResults + k] != want[k]) throw new Exception($"group {g} of {size} threads, thread {t}, value {k}: {got[(g * size + t) * WgSizeResults + k]}, expected {want[k]}");
                    }
                }
            }
        });

        [TestMethod]
        public async Task WarpGroupOperations_AllReduceInALoop() => await WgRoundsTest("AllReduce", 0);

        [TestMethod]
        public async Task WarpGroupOperations_BroadcastInALoop() => await WgRoundsTest("Broadcast", 1);

        [TestMethod]
        public async Task WarpGroupOperations_InclusiveScanInALoop() => await WgRoundsTest("InclusiveScan", 2);

        [TestMethod]
        public async Task WarpGroupOperations_ExclusiveScanInALoop() => await WgRoundsTest("ExclusiveScan", 3);

        [TestMethod]
        public async Task WarpGroupOperations_WarpReduceInALoop() => await WgRoundsTest("AllReduce of a warp", 4);

        [TestMethod]
        public async Task WarpGroupOperations_WarpInclusiveScanInALoop() => await WgRoundsTest("InclusiveScan of a warp", 5);

        [TestMethod]
        public async Task WarpGroupOperations_WarpExclusiveScanInALoop() => await WgRoundsTest("ExclusiveScan of a warp", 6);

        // --- broadcasts of several types in one kernel, and of a struct (lowered to one broadcast per field) ---
        struct WgMixed { public int A; public float B; public long C; }

        static void WgMixedBroadcastKernel(ArrayView<int> input, ArrayView<int> output)
        {
            int size = Group.DimX, g = Grid.IdxX * size + Group.IdxX;
            int a = Group.Broadcast(input[g], 1);
            float b = Group.Broadcast(input[g] * 0.5f, 2);
            long c = Group.Broadcast(input[g] * 0x1_0000_0001L, 3);
            WgMixed s = default;
            s.A = input[g]; s.B = input[g] * 0.25f; s.C = input[g] * 0x1_0000_0001L;
            s = Group.Broadcast(s, 4);
            output[g * 8] = a;
            output[g * 8 + 1] = (int)(b * 2);
            output[g * 8 + 2] = (int)c;
            output[g * 8 + 3] = (int)(c >> 32);
            output[g * 8 + 4] = s.A;
            output[g * 8 + 5] = (int)(s.B * 4);
            output[g * 8 + 6] = (int)s.C;
            output[g * 8 + 7] = (int)(s.C >> 32);
        }

        [TestMethod]
        public async Task WarpGroupOperations_BroadcastsOfSeveralTypes() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no communication between threads");
            const int groups = 3, size = 32, n = groups * size;
            var data = new int[n];
            for (int i = 0; i < n; i++) data[i] = i * 13 + 7;
            using var input = accelerator.Allocate1D(data);
            using var output = accelerator.Allocate1D<int>(n * 8);
            accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<int>>(WgMixedBroadcastKernel)(new KernelConfig(groups, size), input.View, output.View);
            await accelerator.SynchronizeAsync();
            var got = await output.CopyToHostAsync<int>();
            for (int g = 0; g < n; g++)
                for (int k = 0; k < 8; k++)
                {
                    int source = k == 0 ? 1 : k == 1 ? 2 : k < 4 ? 3 : 4, want = data[g / size * size + source];
                    if (got[g * 8 + k] != want) throw new Exception($"thread {g} value {k} is {got[g * 8 + k]}, expected {want}");
                }
        });

        // --- the shared memory of one kernel: an array with an odd number of ints before one of longs, a dynamic array, and what
        // broadcasts need on a backend that has none. On Wasm the longs lay at a multiple of 4 (an atomic access traps there), and
        // the broadcasts' values lay in the dynamic array (until 5.4.96).
        static void WgSharedLayoutKernel(ArrayView<int> input, ArrayView<long> output)
        {
            var ints = SharedMemory.Allocate<int>(33);
            var longs = SharedMemory.Allocate<long>(32);
            var dynamic = SharedMemory.GetDynamic<int>();
            int size = Group.DimX, t = Group.IdxX, g = Grid.IdxX * size + t;
            // what the group before left there is not visible: every element is written before it is read
            for (int i = t; i < dynamic.IntLength; i += size) dynamic[i] = input[g] + i;
            ints[t] = input[g] * 3;
            longs[t] = input[g] * 0x1_0000_0003L;
            Group.Barrier();
            int a = Group.Broadcast(input[g], 1);
            long b = Group.Broadcast(input[g] * 5L, 2);
            int c = Group.Broadcast(input[g] * 7, 3);
            output[g * 6] = ints[(t + 1) % size];
            output[g * 6 + 1] = longs[(t + 2) % size];
            output[g * 6 + 2] = dynamic[(t * 2 + 3) % dynamic.IntLength];
            output[g * 6 + 3] = a;
            output[g * 6 + 4] = b;
            output[g * 6 + 5] = c;
        }

        [TestMethod]
        public async Task WarpGroupOperations_BroadcastsBesideSharedArrays() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no shared memory");
            const int groups = 3, size = 32, n = groups * size, length = 45;
            var data = new int[n];
            for (int i = 0; i < n; i++) data[i] = i * 13 + 7;
            using var input = accelerator.Allocate1D(data);
            using var output = accelerator.Allocate1D<long>(n * 6);
            accelerator.LoadStreamKernel<ArrayView<int>, ArrayView<long>>(WgSharedLayoutKernel)(
                new KernelConfig(groups, size, SharedMemoryConfig.RequestDynamic<int>(length)), input.View, output.View);
            await accelerator.SynchronizeAsync();
            var got = await output.CopyToHostAsync<long>();
            for (int g = 0; g < n; g++)
            {
                int first = g / size * size, t = g - first, d = (t * 2 + 3) % length;
                long[] want = { data[first + (t + 1) % size] * 3, data[first + (t + 2) % size] * 0x1_0000_0003L, data[first + d % size] + d, data[first + 1], data[first + 2] * 5L, data[first + 3] * 7 };
                for (int k = 0; k < want.Length; k++)
                    if (got[g * 6 + k] != want[k]) throw new Exception($"thread {g} value {k} is {got[g * 6 + k]}, expected {want[k]}");
            }
        });
    }
}
