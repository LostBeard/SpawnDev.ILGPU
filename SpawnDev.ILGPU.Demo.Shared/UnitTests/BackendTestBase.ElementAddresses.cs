using System;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;
using Half = ILGPU.Half;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // `ref var e = ref items[i];` computes the element's address in one block; the loads and stores through it are in others.
    // Each kind of element has its own addressing in WGSL and GLSL (64-bit values as two words, 8 and 16 bits as a part of one).
    // On WebGL the index of a 64-bit element was undeclared in the other blocks of a kernel with a goto into a loop.
    public abstract partial class BackendTestBase
    {
        private static void ElementLoop(ref int e, int x)
        {
            int n = (x & 3) + 1;
            if ((x & 4) != 0) goto inside;
        again:
            e = e + FieldAddressWork(x + n);
        inside:
            if ((x & 8) == 0) e = e + (FieldAddressWork(n) ^ x);
            if (--n > 0) goto again;
        }

        private static void ElementBranch(ref int e, int x)
        {
            e = e + FieldAddressWork(x);
            for (int k = 0; k < (x & 3); k++)
            {
                if ((x >> k & 4) != 0) e = e + FieldAddressWork(k); else e = e + x;
            }
        }

        public struct ElementIntViews { public int Add; public ArrayView<int> Items; }
        private static void ElementLoopIntKernel(Index1D i, ArrayView<int> items) => ElementLoop(ref items[i], i);
        private static void ElementBranchIntKernel(Index1D i, ArrayView<int> items) => ElementBranch(ref items[i], i);
        private static void ElementStructIntKernel(Index1D i, ElementIntViews views) => ElementLoop(ref views.Items[i], i + views.Add);

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static int ElementFunctionInt(ArrayView<int> items, int i)
        {
            ElementLoop(ref items[i], i);
            ElementBranch(ref items[i], i + 1);
            return i ^ 5;
        }

        private static void ElementFunctionIntKernel(Index1D i, ArrayView<int> items)
        {
            int more = ElementFunctionInt(items, i);
            if ((more & 1) != 0) ElementBranch(ref items[i], more);
        }

        private static void ElementLoop(ref long e, int x)
        {
            int n = (x & 3) + 1;
            if ((x & 4) != 0) goto inside;
        again:
            e = e + FieldAddressWork(x + n) * 0x100000001L;
        inside:
            if ((x & 8) == 0) e = e + (FieldAddressWork(n) ^ x) * 0x100000001L;
            if (--n > 0) goto again;
        }

        private static void ElementBranch(ref long e, int x)
        {
            e = e + FieldAddressWork(x) * 0x100000001L;
            for (int k = 0; k < (x & 3); k++)
            {
                if ((x >> k & 4) != 0) e = e + FieldAddressWork(k) * 0x100000001L; else e = e + x * 0x100000001L;
            }
        }

        public struct ElementLongViews { public int Add; public ArrayView<long> Items; }
        private static void ElementLoopLongKernel(Index1D i, ArrayView<long> items) => ElementLoop(ref items[i], i);
        private static void ElementBranchLongKernel(Index1D i, ArrayView<long> items) => ElementBranch(ref items[i], i);
        private static void ElementStructLongKernel(Index1D i, ElementLongViews views) => ElementLoop(ref views.Items[i], i + views.Add);

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static int ElementFunctionLong(ArrayView<long> items, int i)
        {
            ElementLoop(ref items[i], i);
            ElementBranch(ref items[i], i + 1);
            return i ^ 5;
        }

        private static void ElementFunctionLongKernel(Index1D i, ArrayView<long> items)
        {
            int more = ElementFunctionLong(items, i);
            if ((more & 1) != 0) ElementBranch(ref items[i], more);
        }

        private static void ElementLoop(ref double e, int x)
        {
            int n = (x & 3) + 1;
            if ((x & 4) != 0) goto inside;
        again:
            e = e + (FieldAddressWork(x + n) & 1023);
        inside:
            if ((x & 8) == 0) e = e + ((FieldAddressWork(n) ^ x) & 1023);
            if (--n > 0) goto again;
        }

        private static void ElementBranch(ref double e, int x)
        {
            e = e + (FieldAddressWork(x) & 1023);
            for (int k = 0; k < (x & 3); k++)
            {
                if ((x >> k & 4) != 0) e = e + (FieldAddressWork(k) & 1023); else e = e + (x & 1023);
            }
        }

        public struct ElementDoubleViews { public int Add; public ArrayView<double> Items; }
        private static void ElementLoopDoubleKernel(Index1D i, ArrayView<double> items) => ElementLoop(ref items[i], i);
        private static void ElementBranchDoubleKernel(Index1D i, ArrayView<double> items) => ElementBranch(ref items[i], i);
        private static void ElementStructDoubleKernel(Index1D i, ElementDoubleViews views) => ElementLoop(ref views.Items[i], i + views.Add);

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static int ElementFunctionDouble(ArrayView<double> items, int i)
        {
            ElementLoop(ref items[i], i);
            ElementBranch(ref items[i], i + 1);
            return i ^ 5;
        }

        private static void ElementFunctionDoubleKernel(Index1D i, ArrayView<double> items)
        {
            int more = ElementFunctionDouble(items, i);
            if ((more & 1) != 0) ElementBranch(ref items[i], more);
        }

        private static void ElementLoop(ref float e, int x)
        {
            int n = (x & 3) + 1;
            if ((x & 4) != 0) goto inside;
        again:
            e = e + (FieldAddressWork(x + n) & 1023);
        inside:
            if ((x & 8) == 0) e = e + ((FieldAddressWork(n) ^ x) & 1023);
            if (--n > 0) goto again;
        }

        private static void ElementBranch(ref float e, int x)
        {
            e = e + (FieldAddressWork(x) & 1023);
            for (int k = 0; k < (x & 3); k++)
            {
                if ((x >> k & 4) != 0) e = e + (FieldAddressWork(k) & 1023); else e = e + (x & 1023);
            }
        }

        public struct ElementFloatViews { public int Add; public ArrayView<float> Items; }
        private static void ElementLoopFloatKernel(Index1D i, ArrayView<float> items) => ElementLoop(ref items[i], i);
        private static void ElementBranchFloatKernel(Index1D i, ArrayView<float> items) => ElementBranch(ref items[i], i);
        private static void ElementStructFloatKernel(Index1D i, ElementFloatViews views) => ElementLoop(ref views.Items[i], i + views.Add);

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static int ElementFunctionFloat(ArrayView<float> items, int i)
        {
            ElementLoop(ref items[i], i);
            ElementBranch(ref items[i], i + 1);
            return i ^ 5;
        }

        private static void ElementFunctionFloatKernel(Index1D i, ArrayView<float> items)
        {
            int more = ElementFunctionFloat(items, i);
            if ((more & 1) != 0) ElementBranch(ref items[i], more);
        }

        private static void ElementLoop(ref byte e, int x)
        {
            int n = (x & 3) + 1;
            if ((x & 4) != 0) goto inside;
        again:
            e = (byte)(e + FieldAddressWork(x + n));
        inside:
            if ((x & 8) == 0) e = (byte)(e + (FieldAddressWork(n) ^ x));
            if (--n > 0) goto again;
        }

        private static void ElementBranch(ref byte e, int x)
        {
            e = (byte)(e + FieldAddressWork(x));
            for (int k = 0; k < (x & 3); k++)
            {
                if ((x >> k & 4) != 0) e = (byte)(e + FieldAddressWork(k)); else e = (byte)(e + x);
            }
        }

        public struct ElementByteViews { public int Add; public ArrayView<byte> Items; }
        private static void ElementLoopByteKernel(Index1D i, ArrayView<byte> items) => ElementLoop(ref items[i], i);
        private static void ElementBranchByteKernel(Index1D i, ArrayView<byte> items) => ElementBranch(ref items[i], i);
        private static void ElementStructByteKernel(Index1D i, ElementByteViews views) => ElementLoop(ref views.Items[i], i + views.Add);

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static int ElementFunctionByte(ArrayView<byte> items, int i)
        {
            ElementLoop(ref items[i], i);
            ElementBranch(ref items[i], i + 1);
            return i ^ 5;
        }

        private static void ElementFunctionByteKernel(Index1D i, ArrayView<byte> items)
        {
            int more = ElementFunctionByte(items, i);
            if ((more & 1) != 0) ElementBranch(ref items[i], more);
        }

        private static void ElementLoop(ref short e, int x)
        {
            int n = (x & 3) + 1;
            if ((x & 4) != 0) goto inside;
        again:
            e = (short)(e + FieldAddressWork(x + n));
        inside:
            if ((x & 8) == 0) e = (short)(e + (FieldAddressWork(n) ^ x));
            if (--n > 0) goto again;
        }

        private static void ElementBranch(ref short e, int x)
        {
            e = (short)(e + FieldAddressWork(x));
            for (int k = 0; k < (x & 3); k++)
            {
                if ((x >> k & 4) != 0) e = (short)(e + FieldAddressWork(k)); else e = (short)(e + x);
            }
        }

        public struct ElementShortViews { public int Add; public ArrayView<short> Items; }
        private static void ElementLoopShortKernel(Index1D i, ArrayView<short> items) => ElementLoop(ref items[i], i);
        private static void ElementBranchShortKernel(Index1D i, ArrayView<short> items) => ElementBranch(ref items[i], i);
        private static void ElementStructShortKernel(Index1D i, ElementShortViews views) => ElementLoop(ref views.Items[i], i + views.Add);

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static int ElementFunctionShort(ArrayView<short> items, int i)
        {
            ElementLoop(ref items[i], i);
            ElementBranch(ref items[i], i + 1);
            return i ^ 5;
        }

        private static void ElementFunctionShortKernel(Index1D i, ArrayView<short> items)
        {
            int more = ElementFunctionShort(items, i);
            if ((more & 1) != 0) ElementBranch(ref items[i], more);
        }

        private static void ElementLoop(ref Half e, int x)
        {
            int n = (x & 3) + 1;
            if ((x & 4) != 0) goto inside;
        again:
            e = (Half)((float)e + (FieldAddressWork(x + n) & 3));
        inside:
            if ((x & 8) == 0) e = (Half)((float)e + ((FieldAddressWork(n) ^ x) & 3));
            if (--n > 0) goto again;
        }

        private static void ElementBranch(ref Half e, int x)
        {
            e = (Half)((float)e + (FieldAddressWork(x) & 3));
            for (int k = 0; k < (x & 3); k++)
            {
                if ((x >> k & 4) != 0) e = (Half)((float)e + (FieldAddressWork(k) & 3)); else e = (Half)((float)e + (x & 3));
            }
        }

        public struct ElementHalfViews { public int Add; public ArrayView<Half> Items; }
        private static void ElementLoopHalfKernel(Index1D i, ArrayView<Half> items) => ElementLoop(ref items[i], i);
        private static void ElementBranchHalfKernel(Index1D i, ArrayView<Half> items) => ElementBranch(ref items[i], i);
        private static void ElementStructHalfKernel(Index1D i, ElementHalfViews views) => ElementLoop(ref views.Items[i], i + views.Add);

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static int ElementFunctionHalf(ArrayView<Half> items, int i)
        {
            ElementLoop(ref items[i], i);
            ElementBranch(ref items[i], i + 1);
            return i ^ 5;
        }

        private static void ElementFunctionHalfKernel(Index1D i, ArrayView<Half> items)
        {
            int more = ElementFunctionHalf(items, i);
            if ((more & 1) != 0) ElementBranch(ref items[i], more);
        }

        private async Task ElementAddressCheck<T>(Accelerator accelerator, Action<ArrayView<T>> run, Func<int, T> value, Action<T[], int> expected)
            where T : unmanaged, IEquatable<T>
        {
            // 8 elements before and behind the view: a wrong offset shows
            const int N = 256;
            var items = Enumerable.Range(0, N + 16).Select(value).ToArray();
            using var buffer = accelerator.Allocate1D(items);
            run(buffer.View.SubView(8, N).AsContiguous());
            await accelerator.SynchronizeAsync();
            var got = await buffer.CopyToHostAsync<T>();
            var view = items.AsSpan(8, N).ToArray();
            for (int i = 0; i < N; i++) expected(view, i);
            view.CopyTo(items, 8);
            for (int i = 0; i < items.Length; i++)
            {
                if (!got[i].Equals(items[i]))
                    throw new Exception($"{typeof(T).Name}: element {i - 8} is {got[i]}, expected {items[i]}");
            }
        }

        [TestMethod]
        public async Task ElementAddress_UsedInALoopWithTwoEntries() => await RunTest(async accelerator =>
        {
            await ElementAddressCheck<int>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(ElementLoopIntKernel)((Index1D)v.Length, v), i => i * 3, (items, i) => ElementLoop(ref items[i], i));
            await ElementAddressCheck<long>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>>(ElementLoopLongKernel)((Index1D)v.Length, v), i => i * 0x700000001L, (items, i) => ElementLoop(ref items[i], i));
            await ElementAddressCheck<double>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<double>>(ElementLoopDoubleKernel)((Index1D)v.Length, v), i => i * 0.25, (items, i) => ElementLoop(ref items[i], i));
            await ElementAddressCheck<float>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>>(ElementLoopFloatKernel)((Index1D)v.Length, v), i => i * 0.5f, (items, i) => ElementLoop(ref items[i], i));
            await ElementAddressCheck<byte>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>>(ElementLoopByteKernel)((Index1D)v.Length, v), i => (byte)(i * 5), (items, i) => ElementLoop(ref items[i], i));
            await ElementAddressCheck<short>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<short>>(ElementLoopShortKernel)((Index1D)v.Length, v), i => (short)(i * 321), (items, i) => ElementLoop(ref items[i], i));
            await ElementAddressCheck<Half>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<Half>>(ElementLoopHalfKernel)((Index1D)v.Length, v), i => (Half)(float)(i & 31), (items, i) => ElementLoop(ref items[i], i));
        });

        [TestMethod]
        public async Task ElementAddress_UsedInBranchesOfALoop() => await RunTest(async accelerator =>
        {
            await ElementAddressCheck<int>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(ElementBranchIntKernel)((Index1D)v.Length, v), i => i * 3, (items, i) => ElementBranch(ref items[i], i));
            await ElementAddressCheck<long>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>>(ElementBranchLongKernel)((Index1D)v.Length, v), i => i * 0x700000001L, (items, i) => ElementBranch(ref items[i], i));
            await ElementAddressCheck<double>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<double>>(ElementBranchDoubleKernel)((Index1D)v.Length, v), i => i * 0.25, (items, i) => ElementBranch(ref items[i], i));
            await ElementAddressCheck<float>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>>(ElementBranchFloatKernel)((Index1D)v.Length, v), i => i * 0.5f, (items, i) => ElementBranch(ref items[i], i));
            await ElementAddressCheck<byte>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>>(ElementBranchByteKernel)((Index1D)v.Length, v), i => (byte)(i * 5), (items, i) => ElementBranch(ref items[i], i));
            await ElementAddressCheck<short>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<short>>(ElementBranchShortKernel)((Index1D)v.Length, v), i => (short)(i * 321), (items, i) => ElementBranch(ref items[i], i));
            await ElementAddressCheck<Half>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<Half>>(ElementBranchHalfKernel)((Index1D)v.Length, v), i => (Half)(float)(i & 31), (items, i) => ElementBranch(ref items[i], i));
        });

        [TestMethod]
        public async Task ElementAddress_OfAViewInAStruct() => await RunTest(async accelerator =>
        {
            bool webGL = accelerator.AcceleratorType == AcceleratorType.WebGL; // refuses views of 64-bit values in structs
            await ElementAddressCheck<int>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ElementIntViews>(ElementStructIntKernel)((Index1D)v.Length, new ElementIntViews { Add = 3, Items = v }), i => i * 3, (items, i) => ElementLoop(ref items[i], i + 3));
            if (!webGL) await ElementAddressCheck<long>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ElementLongViews>(ElementStructLongKernel)((Index1D)v.Length, new ElementLongViews { Add = 3, Items = v }), i => i * 0x700000001L, (items, i) => ElementLoop(ref items[i], i + 3));
            if (!webGL) await ElementAddressCheck<double>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ElementDoubleViews>(ElementStructDoubleKernel)((Index1D)v.Length, new ElementDoubleViews { Add = 3, Items = v }), i => i * 0.25, (items, i) => ElementLoop(ref items[i], i + 3));
            await ElementAddressCheck<float>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ElementFloatViews>(ElementStructFloatKernel)((Index1D)v.Length, new ElementFloatViews { Add = 3, Items = v }), i => i * 0.5f, (items, i) => ElementLoop(ref items[i], i + 3));
            await ElementAddressCheck<byte>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ElementByteViews>(ElementStructByteKernel)((Index1D)v.Length, new ElementByteViews { Add = 3, Items = v }), i => (byte)(i * 5), (items, i) => ElementLoop(ref items[i], i + 3));
            await ElementAddressCheck<short>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ElementShortViews>(ElementStructShortKernel)((Index1D)v.Length, new ElementShortViews { Add = 3, Items = v }), i => (short)(i * 321), (items, i) => ElementLoop(ref items[i], i + 3));
            await ElementAddressCheck<Half>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ElementHalfViews>(ElementStructHalfKernel)((Index1D)v.Length, new ElementHalfViews { Add = 3, Items = v }), i => (Half)(float)(i & 31), (items, i) => ElementLoop(ref items[i], i + 3));
        });

        [TestMethod]
        public async Task ElementAddress_InAFunction() => await RunTest(async accelerator =>
        {
            await ElementAddressCheck<int>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(ElementFunctionIntKernel)((Index1D)v.Length, v), i => i * 3, (items, i) => { ElementLoop(ref items[i], i); ElementBranch(ref items[i], i + 1); if (((i ^ 5) & 1) != 0) ElementBranch(ref items[i], i ^ 5); });
            await ElementAddressCheck<long>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>>(ElementFunctionLongKernel)((Index1D)v.Length, v), i => i * 0x700000001L, (items, i) => { ElementLoop(ref items[i], i); ElementBranch(ref items[i], i + 1); if (((i ^ 5) & 1) != 0) ElementBranch(ref items[i], i ^ 5); });
            await ElementAddressCheck<double>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<double>>(ElementFunctionDoubleKernel)((Index1D)v.Length, v), i => i * 0.25, (items, i) => { ElementLoop(ref items[i], i); ElementBranch(ref items[i], i + 1); if (((i ^ 5) & 1) != 0) ElementBranch(ref items[i], i ^ 5); });
            await ElementAddressCheck<float>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>>(ElementFunctionFloatKernel)((Index1D)v.Length, v), i => i * 0.5f, (items, i) => { ElementLoop(ref items[i], i); ElementBranch(ref items[i], i + 1); if (((i ^ 5) & 1) != 0) ElementBranch(ref items[i], i ^ 5); });
            await ElementAddressCheck<byte>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>>(ElementFunctionByteKernel)((Index1D)v.Length, v), i => (byte)(i * 5), (items, i) => { ElementLoop(ref items[i], i); ElementBranch(ref items[i], i + 1); if (((i ^ 5) & 1) != 0) ElementBranch(ref items[i], i ^ 5); });
            await ElementAddressCheck<short>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<short>>(ElementFunctionShortKernel)((Index1D)v.Length, v), i => (short)(i * 321), (items, i) => { ElementLoop(ref items[i], i); ElementBranch(ref items[i], i + 1); if (((i ^ 5) & 1) != 0) ElementBranch(ref items[i], i ^ 5); });
            await ElementAddressCheck<Half>(accelerator, v => accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<Half>>(ElementFunctionHalfKernel)((Index1D)v.Length, v), i => (Half)(float)(i & 31), (items, i) => { ElementLoop(ref items[i], i); ElementBranch(ref items[i], i + 1); if (((i ^ 5) & 1) != 0) ElementBranch(ref items[i], i ^ 5); });
        });
    }
}
