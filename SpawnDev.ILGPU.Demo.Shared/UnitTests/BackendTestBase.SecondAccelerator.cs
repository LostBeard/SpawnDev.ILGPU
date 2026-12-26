using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.ScanReduceOperations;
using ILGPU.Runtime;
using ILGPU.Runtime.CPU;
using SpawnDev.ILGPU.Wasm;
using SpawnDev.ILGPU.WebGL;
using SpawnDev.ILGPU.WebGPU;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // The browser backends registered some of their math functions after a backend had taken its copy of the table (through 5.4.100), so only
    // the next accelerator of the same context got them. A kernel has to be the same on both.
    public abstract partial class BackendTestBase
    {
        static void SecondAcceleratorFloatKernel(Index1D i, ArrayView<float> x, ArrayView<float> y, ArrayView<float> r)
        {
            float a = x[i], b = y[i];
            int n = x.IntLength;
            r[i] = MathF.Abs(a) + MathF.Truncate(b);
            r[n + i] = MathF.Round(a);
            r[2 * n + i] = MathF.Sign(a) * MathF.Max(a, b) + MathF.Min(a, b);
            r[3 * n + i] = MathF.Pow(MathF.Abs(a), b * 0.25f);
            r[4 * n + i] = MathF.Atan2(a, b);
            r[5 * n + i] = Math.Clamp(a, -2.5f, 3.5f);
            r[6 * n + i] = MathF.FusedMultiplyAdd(a, b, -a);
            r[7 * n + i] = XMath.Rsqrt(MathF.Abs(a)) + XMath.Rcp(b);
            r[8 * n + i] = XMath.IEEERemainder(a, b);
            r[9 * n + i] = XMath.RoundAwayFromZero(a) + MathF.Exp(b * 0.5f);
            r[10 * n + i] = XMath.Pow(MathF.Abs(b), 1.5f) + XMath.Atan2(b, a);
            r[11 * n + i] = XMath.Max(a, XMath.Min(b, 1f)) + XMath.Abs(b) + XMath.Clamp(b, -1f, 2f);
        }
        const int SecondAcceleratorParts = 12;

        static void SecondAcceleratorDoubleKernel(Index1D i, ArrayView<double> x, ArrayView<double> y, ArrayView<double> r)
        {
            double a = x[i], b = y[i];
            int n = x.IntLength;
            r[i] = Math.Abs(a) + Math.Truncate(b);
            r[n + i] = Math.Round(a);
            r[2 * n + i] = Math.Sign(a) * Math.Max(a, b) + Math.Min(a, b);
            r[3 * n + i] = Math.Pow(Math.Abs(a), b * 0.25);
            r[4 * n + i] = Math.Atan2(a, b);
            r[5 * n + i] = Math.Clamp(a, -2.5, 3.5);
            r[6 * n + i] = Math.FusedMultiplyAdd(a, b, -a);
            r[7 * n + i] = XMath.Rsqrt(Math.Abs(a)) + XMath.Rcp(b);
        }

        static void SecondAcceleratorIntKernel(Index1D i, ArrayView<float> x, ArrayView<float> y, ArrayView<int> r)
        {
            int a = (int)(x[i] * 1000f), b = (int)(y[i] * 1000f), n = x.IntLength;
            r[i] = Math.Abs(a) + Math.Sign(b);
            r[n + i] = Math.Max(a, b) - Math.Min(a, b);
            r[2 * n + i] = Math.Clamp(a, -1500, 2500);
            r[3 * n + i] = (int)Math.Max((uint)a, (uint)b);
            r[4 * n + i] = (int)Math.Min((uint)a, 77u) + (int)Math.Clamp((uint)b, 5u, 900u);
        }

        /// <summary>An operation no shader language has.</summary>
        readonly struct SecondAcceleratorProduct : IScanReduceOperation<int>
        {
            public string CLCommand => "";
            public int Identity => 1;
            public int Apply(int first, int second) => first * second;
            public void AtomicApply(ref int target, int value) => throw new NotSupportedException();
        }

        static void SecondAcceleratorGroupKernel(ArrayView<float> x, ArrayView<float> r)
        {
            int i = Grid.GlobalIndex.X, n = x.IntLength;
            r[i] = GroupExtensions.AllReduce<float, AddFloat>(x[i]);
            r[n + i] = GroupExtensions.AllReduce<float, MaxFloat>(x[i]);
            r[2 * n + i] = GroupExtensions.ExclusiveScan<int, AddInt32>((int)x[i]);
            r[3 * n + i] = GroupExtensions.AllReduce<int, SecondAcceleratorProduct>((int)x[i] | 1);
        }

        /// <summary>Another accelerator of the same device and context, with the same options.</summary>
        static async Task<Accelerator> CreateAnother(Accelerator first) => first switch
        {
            WebGPU.WebGPUAccelerator a => await ((WebGPU.WebGPUILGPUDevice)a.Device).CreateAcceleratorAsync(a.Context, a.Backend.Options),
            WebGL.WebGLAccelerator a => ((WebGL.WebGLILGPUDevice)a.Device).CreateAccelerator(a.Context, a.Backend.Options),
            Wasm.WasmAccelerator a => await ((Wasm.WasmILGPUDevice)a.Device).CreateAcceleratorAsync(a.Context, a.Backend.Options),
            _ => await first.Device.CreateAcceleratorAsync(first.Context),
        };

        [TestMethod]
        public async Task SecondAccelerator_ComputesTheSame() => await RunTest(async accelerator =>
        {
            const int n = 256;
            var random = new Random(1226);
            var xs = new float[n]; var ys = new float[n];
            for (int i = 0; i < n; i++)
            {
                xs[i] = i < 16 ? (i - 8) * 0.5f + 0.25f * (i & 1) : (float)(random.NextDouble() * 16 - 8);
                ys[i] = (float)(random.NextDouble() * 8 - 4);
            }

            async Task<(float[] F, double[] D, int[] I, float[] G, List<string> Texts)> Run(Accelerator a)
            {
                var texts = new List<string>();
                void Keep()
                {
                    if (a is WebGPU.WebGPUAccelerator) texts.Add(WebGPU.Backend.WebGPUBackend.LastGeneratedWGSL ?? "");
                    if (a is WebGL.WebGLAccelerator) texts.Add(WebGL.WebGLAccelerator.LastGeneratedGLSL ?? "");
                }
                ShaderArtifactCache.Clear(); // else the second takes the first one's shaders
                using var x = a.Allocate1D(xs); using var y = a.Allocate1D(ys);
                using var f = a.Allocate1D<float>(n * SecondAcceleratorParts);
                a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>>(SecondAcceleratorFloatKernel)(n, x.View, y.View, f.View);
                Keep();
                using var r = a.Allocate1D<int>(n * 5);
                a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<int>>(SecondAcceleratorIntKernel)(n, x.View, y.View, r.View);
                Keep();
                var floats = await f.CopyToHostAsync(); var ints = await r.CopyToHostAsync();

                using var dx = a.Allocate1D(Array.ConvertAll(xs, v => (double)v)); using var dy = a.Allocate1D(Array.ConvertAll(ys, v => (double)v));
                using var d = a.Allocate1D<double>(n * 8);
                a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<double>, ArrayView<double>, ArrayView<double>>(SecondAcceleratorDoubleKernel)(n, dx.View, dy.View, d.View);
                Keep();
                var doubles = await d.CopyToHostAsync();

                var groups = Array.Empty<float>();
                if (a.AcceleratorType != AcceleratorType.WebGL)
                {
                    int size = Math.Min(a.MaxNumThreadsPerGroup, 64);
                    while (n % size != 0) size--;
                    using var g = a.Allocate1D<float>(n * 4);
                    a.LoadStreamKernel<ArrayView<float>, ArrayView<float>>(SecondAcceleratorGroupKernel)(new KernelConfig(n / size, size), x.View, g.View);
                    Keep();
                    groups = await g.CopyToHostAsync();
                }
                return (floats, doubles, ints, groups, texts);
            }

            var first = await Run(accelerator);
            using var second = await CreateAnother(accelerator);
            var other = await Run(second);
            var different = new List<string>();
            void Compare<T>(string name, T[] a, T[] b, Func<T, long> bits) where T : IFormattable
            {
                int last = -1;
                for (int i = 0; i < a.Length; i++)
                    if (bits(a[i]) != bits(b[i]) && i / n != last)
                    {
                        last = i / n;
                        different.Add($"{name} part {last}, x {xs[i % n]:R}, y {ys[i % n]:R}: {a[i]:R}, then {b[i]:R}");
                    }
            }
            Compare("float", first.F, other.F, v => BitConverter.SingleToInt32Bits(v));
            Compare("int", first.I, other.I, v => v);
            Compare("double", first.D, other.D, v => BitConverter.DoubleToInt64Bits(v));
            Compare("group", first.G, other.G, v => BitConverter.SingleToInt32Bits(v));
            for (int k = 0; k < first.Texts.Count; k++)
            {
                string[] a = first.Texts[k].Split('\n'), b = other.Texts[k].Split('\n');
                int line = 0;
                while (line < Math.Min(a.Length, b.Length) && a[line] == b[line]) line++;
                if (first.Texts[k].Length == 0) different.Add($"no text of kernel {k}");
                else if (first.Texts[k] != other.Texts[k])
                    different.Add($"text of kernel {k}, line {line}: {(line < a.Length ? a[line].Trim() : "")} | {(line < b.Length ? b[line].Trim() : "")}");
            }
            if (different.Count > 0) throw new Exception($"a second accelerator differs: {string.Join("; ", different)}");
        });

        static void WithoutAlgorithmsKernel(Index1D i, ArrayView<float> x, ArrayView<float> r, ArrayView<int> s)
        {
            float a = x[i];
            int n = x.IntLength;
            r[i] = MathF.Round(a);
            r[n + i] = MathF.Truncate(a);
            r[2 * n + i] = Math.Clamp(a, -1.5f, 2.5f);
            r[3 * n + i] = MathF.FusedMultiplyAdd(a, a, -a);
            r[4 * n + i] = MathF.Floor(a) + MathF.Ceiling(a) + MathF.Abs(a);
            s[i] = MathF.Sign(a);
            s[n + i] = Math.Clamp((int)a, -1, 2) + Math.Sign((int)a);
        }

        /// <summary>Some of .NET's functions check their arguments and throw, which no kernel can. They have to work without EnableAlgorithms(), too.</summary>
        [TestMethod]
        public async Task MathFunctions_WithoutEnableAlgorithms() => await RunTest(async accelerator =>
        {
            var type = accelerator.AcceleratorType;
            using var context = await Context.CreateAsync(async b =>
            {
                if (type == AcceleratorType.WebGPU) await b.WebGPU();
                else if (type == AcceleratorType.WebGL) await b.WebGL();
                else if (type == AcceleratorType.Wasm) b.Wasm();
                else b.CPU();
            });
            Device? device = null;
            foreach (var d in context.Devices) if (d.AcceleratorType == type || device is null) device = d;
            using var plain = await device!.CreateAcceleratorAsync(context);
            var xs = new float[] { -3.5f, -2.5f, -1.5f, -0.5f, -0.25f, 0f, 0.25f, 0.5f, 1.5f, 2.5f, 3.5f, 1e10f, -1e10f, 7.999999f, 8388607.5f, 0.1f };
            int n = xs.Length;
            using var x = plain.Allocate1D(xs); using var r = plain.Allocate1D<float>(n * 5); using var s = plain.Allocate1D<int>(n * 2);
            plain.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<int>>(WithoutAlgorithmsKernel)(n, x.View, r.View, s.View);
            await plain.SynchronizeAsync();
            var got = await r.CopyToHostAsync(); var signs = await s.CopyToHostAsync();
            var wrong = new List<string>();
            for (int i = 0; i < n; i++)
            {
                float a = xs[i];
                var expected = new[] { MathF.Round(a), MathF.Truncate(a), Math.Clamp(a, -1.5f, 2.5f), MathF.FusedMultiplyAdd(a, a, -a), MathF.Floor(a) + MathF.Ceiling(a) + MathF.Abs(a) };
                for (int k = 0; k < 5; k++) if (got[k * n + i] != expected[k]) wrong.Add($"function {k} of {a:R}: {got[k * n + i]:R} instead of {expected[k]:R}");
                if (signs[i] != MathF.Sign(a)) wrong.Add($"Sign({a:R}) = {signs[i]}");
                int whole = Math.Clamp((int)a, -1, 2) + Math.Sign((int)a);
                if (MathF.Abs(a) < 1e9f && signs[n + i] != whole) wrong.Add($"int {a:R}: {signs[n + i]} instead of {whole}");
            }
            if (wrong.Count > 0) throw new Exception($"{plain.AcceleratorType}: {string.Join("; ", wrong)}");
        });
    }
}
