using System;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Every atomic operation on every type, in the kernel itself and in methods that stay functions of their own (one gets the element by reference, one gets the view): the shader generators have
    // other code for those. The numbers go over the range of the signed types, so that an unsigned Min or Max that compares signed numbers shows.
    public abstract partial class BackendTestBase
    {
        interface IAtomicStep<T> where T : unmanaged { void Apply(ref T target, T value); T Host(T a, T b); }

        struct AtomicAddInt : IAtomicStep<int> { public void Apply(ref int target, int value) => Atomic.Add(ref target, value); public int Host(int a, int b) => unchecked(a + b); }
        struct AtomicMinInt : IAtomicStep<int> { public void Apply(ref int target, int value) => Atomic.Min(ref target, value); public int Host(int a, int b) => Math.Min(a, b); }
        struct AtomicMaxInt : IAtomicStep<int> { public void Apply(ref int target, int value) => Atomic.Max(ref target, value); public int Host(int a, int b) => Math.Max(a, b); }
        struct AtomicAndInt : IAtomicStep<int> { public void Apply(ref int target, int value) => Atomic.And(ref target, value); public int Host(int a, int b) => a & b; }
        struct AtomicOrInt : IAtomicStep<int> { public void Apply(ref int target, int value) => Atomic.Or(ref target, value); public int Host(int a, int b) => a | b; }
        struct AtomicXorInt : IAtomicStep<int> { public void Apply(ref int target, int value) => Atomic.Xor(ref target, value); public int Host(int a, int b) => a ^ b; }
        struct AtomicAddUInt : IAtomicStep<uint> { public void Apply(ref uint target, uint value) => Atomic.Add(ref target, value); public uint Host(uint a, uint b) => unchecked(a + b); }
        struct AtomicMinUInt : IAtomicStep<uint> { public void Apply(ref uint target, uint value) => Atomic.Min(ref target, value); public uint Host(uint a, uint b) => Math.Min(a, b); }
        struct AtomicMaxUInt : IAtomicStep<uint> { public void Apply(ref uint target, uint value) => Atomic.Max(ref target, value); public uint Host(uint a, uint b) => Math.Max(a, b); }
        struct AtomicAndUInt : IAtomicStep<uint> { public void Apply(ref uint target, uint value) => Atomic.And(ref target, value); public uint Host(uint a, uint b) => a & b; }
        struct AtomicOrUInt : IAtomicStep<uint> { public void Apply(ref uint target, uint value) => Atomic.Or(ref target, value); public uint Host(uint a, uint b) => a | b; }
        struct AtomicXorUInt : IAtomicStep<uint> { public void Apply(ref uint target, uint value) => Atomic.Xor(ref target, value); public uint Host(uint a, uint b) => a ^ b; }
        struct AtomicAddLong : IAtomicStep<long> { public void Apply(ref long target, long value) => Atomic.Add(ref target, value); public long Host(long a, long b) => unchecked(a + b); }
        struct AtomicMinLong : IAtomicStep<long> { public void Apply(ref long target, long value) => Atomic.Min(ref target, value); public long Host(long a, long b) => Math.Min(a, b); }
        struct AtomicMaxLong : IAtomicStep<long> { public void Apply(ref long target, long value) => Atomic.Max(ref target, value); public long Host(long a, long b) => Math.Max(a, b); }
        struct AtomicAndLong : IAtomicStep<long> { public void Apply(ref long target, long value) => Atomic.And(ref target, value); public long Host(long a, long b) => a & b; }
        struct AtomicOrLong : IAtomicStep<long> { public void Apply(ref long target, long value) => Atomic.Or(ref target, value); public long Host(long a, long b) => a | b; }
        struct AtomicXorLong : IAtomicStep<long> { public void Apply(ref long target, long value) => Atomic.Xor(ref target, value); public long Host(long a, long b) => a ^ b; }
        struct AtomicAddULong : IAtomicStep<ulong> { public void Apply(ref ulong target, ulong value) => Atomic.Add(ref target, value); public ulong Host(ulong a, ulong b) => unchecked(a + b); }
        struct AtomicMinULong : IAtomicStep<ulong> { public void Apply(ref ulong target, ulong value) => Atomic.Min(ref target, value); public ulong Host(ulong a, ulong b) => Math.Min(a, b); }
        struct AtomicMaxULong : IAtomicStep<ulong> { public void Apply(ref ulong target, ulong value) => Atomic.Max(ref target, value); public ulong Host(ulong a, ulong b) => Math.Max(a, b); }
        struct AtomicAndULong : IAtomicStep<ulong> { public void Apply(ref ulong target, ulong value) => Atomic.And(ref target, value); public ulong Host(ulong a, ulong b) => a & b; }
        struct AtomicOrULong : IAtomicStep<ulong> { public void Apply(ref ulong target, ulong value) => Atomic.Or(ref target, value); public ulong Host(ulong a, ulong b) => a | b; }
        struct AtomicXorULong : IAtomicStep<ulong> { public void Apply(ref ulong target, ulong value) => Atomic.Xor(ref target, value); public ulong Host(ulong a, ulong b) => a ^ b; }
        struct AtomicAddFloat : IAtomicStep<float> { public void Apply(ref float target, float value) => Atomic.Add(ref target, value); public float Host(float a, float b) => unchecked(a + b); }
        struct AtomicMinFloat : IAtomicStep<float> { public void Apply(ref float target, float value) => Atomic.Min(ref target, value); public float Host(float a, float b) => Math.Min(a, b); }
        struct AtomicMaxFloat : IAtomicStep<float> { public void Apply(ref float target, float value) => Atomic.Max(ref target, value); public float Host(float a, float b) => Math.Max(a, b); }
        struct AtomicAddDouble : IAtomicStep<double> { public void Apply(ref double target, double value) => Atomic.Add(ref target, value); public double Host(double a, double b) => unchecked(a + b); }
        struct AtomicMinDouble : IAtomicStep<double> { public void Apply(ref double target, double value) => Atomic.Min(ref target, value); public double Host(double a, double b) => Math.Min(a, b); }
        struct AtomicMaxDouble : IAtomicStep<double> { public void Apply(ref double target, double value) => Atomic.Max(ref target, value); public double Host(double a, double b) => Math.Max(a, b); }

        [MethodImpl(MethodImplOptions.NoInlining)] static void AtomicByReference<T, TStep>(ref T target, T value) where T : unmanaged where TStep : struct, IAtomicStep<T> => default(TStep).Apply(ref target, value);
        [MethodImpl(MethodImplOptions.NoInlining)] static void AtomicInAView<T, TStep>(ArrayView<T> target, int index, T value) where T : unmanaged where TStep : struct, IAtomicStep<T> => default(TStep).Apply(ref target[index], value);

        const int AtomicCells = 5;
        static void AtomicStepKernel<T, TStep>(Index1D i, ArrayView<T> target, ArrayView<T> values) where T : unmanaged where TStep : struct, IAtomicStep<T> => default(TStep).Apply(ref target[i % AtomicCells], values[i]);
        static void AtomicByReferenceKernel<T, TStep>(Index1D i, ArrayView<T> target, ArrayView<T> values) where T : unmanaged where TStep : struct, IAtomicStep<T> => AtomicByReference<T, TStep>(ref target[i % AtomicCells], values[i]);
        static void AtomicInAViewKernel<T, TStep>(Index1D i, ArrayView<T> target, ArrayView<T> values) where T : unmanaged where TStep : struct, IAtomicStep<T> => AtomicInAView<T, TStep>(target, i % AtomicCells, values[i]);

        static async Task<string> AtomicStepCheck<T, TStep>(Accelerator accelerator, string name, Func<int, T> number) where T : unmanaged where TStep : struct, IAtomicStep<T>
        {
            const int n = 200; string wrong = "";
            var values = Enumerable.Range(0, n).Select(number).ToArray(); var start = Enumerable.Range(n, AtomicCells).Select(number).ToArray();
            var want = (T[])start.Clone(); for (int i = 0; i < n; i++) want[i % AtomicCells] = default(TStep).Host(want[i % AtomicCells], values[i]);
            for (int form = 0; form < 3; form++)
            {
                string where = form == 0 ? "in the kernel" : form == 1 ? "in a function, by reference" : "in a function, in a view";
                try
                {
                    using var target = accelerator.Allocate1D(start); using var data = accelerator.Allocate1D(values);
                    accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<T>, ArrayView<T>>(form == 0 ? AtomicStepKernel<T, TStep> : form == 1 ? AtomicByReferenceKernel<T, TStep> : AtomicInAViewKernel<T, TStep>)(n, target.View, data.View);
                    await accelerator.SynchronizeAsync();
                    var got = await target.CopyToHostAsync<T>();
                    for (int k = 0; k < AtomicCells; k++) if (!Equals(got[k], want[k])) { wrong += $"{name} {where}: cell {k} is {got[k]}, on the host {want[k]}\n"; break; }
                }
                // WebGPU has no 64-bit atomics: in a kernel ILGPU makes them from smaller ones, in a function it refuses some
                catch (Exception e) when (form > 0 && accelerator.AcceleratorType == AcceleratorType.WebGPU && Unsafe.SizeOf<T>() == 8 && (e.InnerException ?? e).Message.Contains("is not supported on the WebGPU backend")) { }
                catch (Exception e) when (e is not UnsupportedTestException) { while (e.InnerException != null) e = e.InnerException; wrong += $"{name} {where}: {e.GetType().Name} {(e.Message.Length > 300 ? e.Message[..300] : e.Message)}\n"; }
            }
            return wrong;
        }

        [TestMethod]
        public async Task Atomic_EveryOperation_Int_AlsoInFunctions() => await RunEmulatedTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no atomic operations");
            string wrong = "";
            wrong += await AtomicStepCheck<int, AtomicAddInt>(accelerator, "Atomic.Add of int", k => (k * 73856093) ^ (k << 9));
            wrong += await AtomicStepCheck<int, AtomicMinInt>(accelerator, "Atomic.Min of int", k => (k * 73856093) ^ (k << 9));
            wrong += await AtomicStepCheck<int, AtomicMaxInt>(accelerator, "Atomic.Max of int", k => (k * 73856093) ^ (k << 9));
            wrong += await AtomicStepCheck<int, AtomicAndInt>(accelerator, "Atomic.And of int", k => (k * 73856093) ^ (k << 9));
            wrong += await AtomicStepCheck<int, AtomicOrInt>(accelerator, "Atomic.Or of int", k => (k * 73856093) ^ (k << 9));
            wrong += await AtomicStepCheck<int, AtomicXorInt>(accelerator, "Atomic.Xor of int", k => (k * 73856093) ^ (k << 9));
            if (wrong != "") throw new Exception("\n" + wrong);
        });

        [TestMethod]
        public async Task Atomic_EveryOperation_UInt_AlsoInFunctions() => await RunEmulatedTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no atomic operations");
            string wrong = "";
            wrong += await AtomicStepCheck<uint, AtomicAddUInt>(accelerator, "Atomic.Add of uint", k => (uint)(k * 73856093) ^ (uint)k << 9);
            wrong += await AtomicStepCheck<uint, AtomicMinUInt>(accelerator, "Atomic.Min of uint", k => (uint)(k * 73856093) ^ (uint)k << 9);
            wrong += await AtomicStepCheck<uint, AtomicMaxUInt>(accelerator, "Atomic.Max of uint", k => (uint)(k * 73856093) ^ (uint)k << 9);
            wrong += await AtomicStepCheck<uint, AtomicAndUInt>(accelerator, "Atomic.And of uint", k => (uint)(k * 73856093) ^ (uint)k << 9);
            wrong += await AtomicStepCheck<uint, AtomicOrUInt>(accelerator, "Atomic.Or of uint", k => (uint)(k * 73856093) ^ (uint)k << 9);
            wrong += await AtomicStepCheck<uint, AtomicXorUInt>(accelerator, "Atomic.Xor of uint", k => (uint)(k * 73856093) ^ (uint)k << 9);
            if (wrong != "") throw new Exception("\n" + wrong);
        });

        [TestMethod]
        public async Task Atomic_EveryOperation_Long_AlsoInFunctions() => await RunEmulatedTest(async accelerator =>
        {
            NeedsInt64Atomics(accelerator);
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no atomic operations");
            string wrong = "";
            wrong += await AtomicStepCheck<long, AtomicAddLong>(accelerator, "Atomic.Add of long", k => k * 0x123456789ABCDEFL ^ (long)k << 33);
            wrong += await AtomicStepCheck<long, AtomicMinLong>(accelerator, "Atomic.Min of long", k => k * 0x123456789ABCDEFL ^ (long)k << 33);
            wrong += await AtomicStepCheck<long, AtomicMaxLong>(accelerator, "Atomic.Max of long", k => k * 0x123456789ABCDEFL ^ (long)k << 33);
            wrong += await AtomicStepCheck<long, AtomicAndLong>(accelerator, "Atomic.And of long", k => k * 0x123456789ABCDEFL ^ (long)k << 33);
            wrong += await AtomicStepCheck<long, AtomicOrLong>(accelerator, "Atomic.Or of long", k => k * 0x123456789ABCDEFL ^ (long)k << 33);
            wrong += await AtomicStepCheck<long, AtomicXorLong>(accelerator, "Atomic.Xor of long", k => k * 0x123456789ABCDEFL ^ (long)k << 33);
            if (wrong != "") throw new Exception("\n" + wrong);
        });

        [TestMethod]
        public async Task Atomic_EveryOperation_ULong_AlsoInFunctions() => await RunEmulatedTest(async accelerator =>
        {
            NeedsInt64Atomics(accelerator);
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no atomic operations");
            string wrong = "";
            wrong += await AtomicStepCheck<ulong, AtomicAddULong>(accelerator, "Atomic.Add of ulong", k => (ulong)k * 0x923456789ABCDEFUL ^ (ulong)k << 33);
            wrong += await AtomicStepCheck<ulong, AtomicMinULong>(accelerator, "Atomic.Min of ulong", k => (ulong)k * 0x923456789ABCDEFUL ^ (ulong)k << 33);
            wrong += await AtomicStepCheck<ulong, AtomicMaxULong>(accelerator, "Atomic.Max of ulong", k => (ulong)k * 0x923456789ABCDEFUL ^ (ulong)k << 33);
            wrong += await AtomicStepCheck<ulong, AtomicAndULong>(accelerator, "Atomic.And of ulong", k => (ulong)k * 0x923456789ABCDEFUL ^ (ulong)k << 33);
            wrong += await AtomicStepCheck<ulong, AtomicOrULong>(accelerator, "Atomic.Or of ulong", k => (ulong)k * 0x923456789ABCDEFUL ^ (ulong)k << 33);
            wrong += await AtomicStepCheck<ulong, AtomicXorULong>(accelerator, "Atomic.Xor of ulong", k => (ulong)k * 0x923456789ABCDEFUL ^ (ulong)k << 33);
            if (wrong != "") throw new Exception("\n" + wrong);
        });

        [TestMethod]
        public async Task Atomic_EveryOperation_Float_AlsoInFunctions() => await RunEmulatedTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no atomic operations");
            string wrong = "";
            wrong += await AtomicStepCheck<float, AtomicAddFloat>(accelerator, "Atomic.Add of float", k => (k * 37 % 101 - 50) * 0.25f);
            wrong += await AtomicStepCheck<float, AtomicMinFloat>(accelerator, "Atomic.Min of float", k => (k * 37 % 101 - 50) * 0.25f);
            wrong += await AtomicStepCheck<float, AtomicMaxFloat>(accelerator, "Atomic.Max of float", k => (k * 37 % 101 - 50) * 0.25f);
            if (wrong != "") throw new Exception("\n" + wrong);
        });

        [TestMethod]
        public async Task Atomic_EveryOperation_Double_AlsoInFunctions() => await RunEmulatedTest(async accelerator =>
        {
            NeedsInt64Atomics(accelerator);
            if (accelerator.AcceleratorType == AcceleratorType.WebGL) throw new UnsupportedTestException("WebGL has no atomic operations");
            string wrong = "";
            wrong += await AtomicStepCheck<double, AtomicAddDouble>(accelerator, "Atomic.Add of double", k => (k * 37 % 101 - 50) * 0.25);
            wrong += await AtomicStepCheck<double, AtomicMinDouble>(accelerator, "Atomic.Min of double", k => (k * 37 % 101 - 50) * 0.25);
            wrong += await AtomicStepCheck<double, AtomicMaxDouble>(accelerator, "Atomic.Max of double", k => (k * 37 % 101 - 50) * 0.25);
            if (wrong != "") throw new Exception("\n" + wrong);
        });
    }
}
