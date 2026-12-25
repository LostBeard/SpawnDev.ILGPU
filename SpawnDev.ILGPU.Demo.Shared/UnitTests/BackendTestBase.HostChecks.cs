using System;
using System.Linq;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Algorithms.Random;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // A wrong sub-view, index or stride on the host was a failed Trace.Assert: .NET ends the process then, in release builds, too. Now it is an exception (HostCheck).
    public abstract partial class BackendTestBase
    {
        static void AddOneToView(Index1D i, ArrayView<int> v) => v[i]++;
        static void CountRestKernel(Index1D i, ArrayView<int> v, ArrayView<int> rest, ArrayView<int> o) => o[i] = (int)rest.Length * 100 + (i < rest.Length ? rest[i] : v[i]);

        [TestMethod]
        public async Task HostChecks_ThrowInsteadOfEndingTheProgram() => await RunTest(async accelerator =>
        {
            var wrong = new System.Text.StringBuilder();
            void Throws<T>(string name, Action action) where T : Exception
            {
                try { action(); wrong.Append($" {name}: nothing thrown;"); }
                catch (T) { }
                catch (Exception e) { wrong.Append($" {name}: {e.GetType().Name} instead of {typeof(T).Name} ({e.Message});"); }
            }
            using var buffer = accelerator.Allocate1D(Enumerable.Range(1, 8).ToArray()); ArrayView<int> view = buffer.View;
            using var plane = accelerator.Allocate2DDenseX<int>(new Index2D(4, 3));
            Throws<ArgumentOutOfRangeException>("SubView(9)", () => view.SubView(9));
            Throws<ArgumentOutOfRangeException>("SubView(-1, 2)", () => view.SubView(-1, 2));
            Throws<ArgumentOutOfRangeException>("SubView(2, 7)", () => view.SubView(2, 7));
            Throws<ArgumentOutOfRangeException>("SubView(2, -1)", () => view.SubView(2, -1));
            Throws<ArgumentOutOfRangeException>("SubView(1, long.MaxValue)", () => view.SubView(1, long.MaxValue));
            Throws<IndexOutOfRangeException>("1D SubView(6, 3)", () => buffer.View.SubView(6, 3));
            Throws<IndexOutOfRangeException>("2D SubView", () => plane.View.SubView(new Index2D(2, 1), new Index2D(3, 1)));
            Throws<OverflowException>("ToIntIndex", () => new LongIndex1D(5_000_000_000).ToIntIndex());
            Throws<ArgumentOutOfRangeException>("a stride of 0", () => new Stride2D.DenseX(0));
            Throws<InvalidOperationException>("a general stride", () => new Stride3D.General(new Index3D(1, 64, 8)).ReconstructFromElementIndex(3));
            Throws<ArgumentOutOfRangeException>("XorShift32(0)", () => new XorShift32(0));
            if (accelerator.AcceleratorType is AcceleratorType.CPU or AcceleratorType.Velocity)
            {
                Throws<IndexOutOfRangeException>("an element of the host", () => view[8] = 1);
                Throws<IndexOutOfRangeException>("a negative element of the host", () => view[-1] = 1);
            }
            else Throws<InvalidOperationException>("an element of a device", () => view[0] = 1);

            // The empty rest at the end is no mistake, neither here nor as an argument of a kernel
            var rest = view.SubView(8); var last = view.SubView(8, 0);
            if (rest.Length != 0 || last.Length != 0) wrong.Append(" the rest is not empty;");
            using var o = accelerator.Allocate1D<int>(8);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(AddOneToView)(0, rest);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(CountRestKernel)(8, view, last, o.View); await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync<int>(); if (!got.SequenceEqual(Enumerable.Range(1, 8))) wrong.Append($" the kernel gave {string.Join(",", got)};");
            if (wrong.Length > 0) throw new Exception(wrong.ToString());
        });
    }
}
