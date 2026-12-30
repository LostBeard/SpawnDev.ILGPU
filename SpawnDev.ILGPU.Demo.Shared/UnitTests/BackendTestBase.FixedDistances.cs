using System;
using System.Linq;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Backends.EntryPoints;
using ILGPU.Backends.PTX;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // view[i + 3] on CUDA is the address of view[i] and a fixed distance (PTXCodeGenerator.Views.cs).
    public abstract partial class BackendTestBase
    {
        public struct FixedDistancePair { public int X; public long Y; }

        static void FixedDistanceIntKernel(Index1D i, ArrayView<int> a, ArrayView<byte> b, ArrayView<FixedDistancePair> p, ArrayView<long> o)
        {
            int j = i + 8;
            var pair = p[j + 2];
            o[2 * i] = a[j - 8] + 3L * a[j - 1] + 5L * a[j] + 7L * a[j + 3] + 11L * b[j + 1] + 13L * b[j - 2] + pair.X + 17L * pair.Y;
            // unsigned, and past its end: 2^32 - 3 and 5 are 2
            uint u = (uint)(i & 7) - 3u;
            o[2 * i + 1] = a[(int)(u + 5u)] - 2L * a[(int)((uint)j - 2u)];
        }

        static void FixedDistanceLongKernel(Index1D i, ArrayView<int> a, ArrayView<byte> b, ArrayView<FixedDistancePair> p, ArrayView<long> o)
        {
            long j = (long)i.X + 8;
            var pair = p[j + 2];
            o[2L * i.X] = a[j - 8] + 3L * a[j - 1] + 5L * a[j] + 7L * a[j + 3] + 11L * b[j + 1] + 13L * b[j - 2] + pair.X + 17L * pair.Y;
            o[2L * i.X + 1] = a[(long)(i.X & 7) + 2] - 2L * a[j - 2];
        }

        static void FixedDistanceSharedKernel(ArrayView<int> a, ArrayView<byte> b, ArrayView<FixedDistancePair> p, ArrayView<long> o)
        {
            var shared = SharedMemory.Allocate1D<int>(80);
            int l = Group.IdxX, g = Grid.IdxX * Group.DimX;
            shared[l + 8] = a[g + l + 8];
            Group.Barrier();
            int k = (l & 31) + 16;
            o[2 * (g + l)] = shared[k - 8] + 3L * shared[k + 1] + 5L * shared[k + 24];
            o[2 * (g + l) + 1] = k;
        }

        static void FixedDistanceAtomicKernel(Index1D i, ArrayView<int> a, ArrayView<byte> b, ArrayView<FixedDistancePair> p, ArrayView<long> o)
            => Atomic.Add(ref o[(i & 255) + 3], a[i]);

        [TestMethod]
        public async Task FixedDistances_FromOneAddress_ReachTheRightElements() => await RunTest(async accelerator =>
        {
            if (accelerator is not CudaAccelerator cuda)
                throw new UnsupportedTestException($"{accelerator.AcceleratorType}: how CUDA addresses neighbours");
            const int n = 4096, room = 16;
            var a = new int[n + room]; var b = new byte[n + room]; var p = new FixedDistancePair[n + room];
            for (int i = 0; i < a.Length; i++) { a[i] = i * 40503 + 7; b[i] = (byte)(i * 31 + 5); p[i] = new() { X = i * 7919 - 100000, Y = i * 1000003L }; }
            using var ab = accelerator.Allocate1D(a); using var bb = accelerator.Allocate1D(b); using var pb = accelerator.Allocate1D(p);
            using var ob = accelerator.Allocate1D<long>(2 * n);

            var near = new long[2 * n]; var shared = new long[2 * n]; var atomic = new long[2 * n];
            for (int i = 0; i < n; i++)
            {
                int j = i + 8, k = (i % 64 & 31) + 16, g = i / 64 * 64;
                near[2 * i] = a[j - 8] + 3L * a[j - 1] + 5L * a[j] + 7L * a[j + 3] + 11L * b[j + 1] + 13L * b[j - 2] + p[j + 2].X + 17L * p[j + 2].Y;
                near[2 * i + 1] = a[(i & 7) + 2] - 2L * a[j - 2];
                shared[2 * i] = a[g + k - 8] + 3L * a[g + k + 1] + 5L * a[g + k + 24];
                shared[2 * i + 1] = k;
                atomic[(i & 255) + 3] += a[i];
            }

            var wrong = new System.Collections.Generic.List<string>();
            async Task Check(string name, EntryPointDescription entry, Action launch, long[] want, bool folds)
            {
                ob.MemSetToZero();
                launch();
                await accelerator.SynchronizeAsync();
                var got = await ob.CopyToHostAsync<long>();
                int bad = 0, at = -1;
                for (int i = 0; i < want.Length; i++) if (got[i] != want[i]) { bad++; if (at < 0) at = i; }
                if (bad > 0) wrong.Add($"{name}: {bad} of {want.Length} wrong, first at {at}: {got[at]}, want {want[at]}");
                var ptx = ((PTXCompiledKernel)cuda.Backend.Compile(entry, default)).PTXAssembly;
                int distances = System.Text.RegularExpressions.Regex.Matches(ptx, @"add\.u64\s+(%rd\d+), \1, -?\d+;").Count;
                if (folds != distances > 0) wrong.Add($"{name}: {distances} fixed distances");
            }
            var simple = new (Action<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<FixedDistancePair>, ArrayView<long>> Kernel, long[] Want, bool Folds)[]
                { (FixedDistanceIntKernel, near, true), (FixedDistanceLongKernel, near, true), (FixedDistanceAtomicKernel, atomic, false) };
            foreach (var (kernel, want, folds) in simple)
                await Check(kernel.Method.Name, EntryPointDescription.FromImplicitlyGroupedKernel(kernel.Method),
                    () => accelerator.LoadAutoGroupedStreamKernel(kernel)((Index1D)n, ab.View, bb.View, pb.View, ob.View), want, folds);
            Action<ArrayView<int>, ArrayView<byte>, ArrayView<FixedDistancePair>, ArrayView<long>> grouped = FixedDistanceSharedKernel;
            await Check(grouped.Method.Name, EntryPointDescription.FromExplicitlyGroupedKernel(grouped.Method),
                () => accelerator.LoadStreamKernel(grouped)(new KernelConfig(n / 64, 64), ab.View, bb.View, pb.View, ob.View), shared, true);
            if (wrong.Count > 0) throw new Exception(string.Join("; ", wrong));
        });
    }
}
