using System;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // System.Threading.Interlocked in kernels does what it does on the host. It was replaced by ILGPU's Atomic as it stood, and Atomic differs: Atomic.Add returns the old value (Interlocked.Add, Increment and Decrement
    // the new one) and Atomic.CompareExchange takes (target, compare, value), Interlocked (target, value, compare). So a kernel compared with the new value and stored the old one, without any error.
    public abstract partial class BackendTestBase
    {
        const int InterlockedCells = 10;

        static void Interlocked32Kernel(Index1D i, ArrayView<int> a, ArrayView<int> r, ArrayView<uint> u, ArrayView<uint> ru, ArrayView<float> f, ArrayView<float> rf)
        {
            int k = i * InterlockedCells, v = i - 20;
            r[k] = Interlocked.Add(ref a[k], v); r[k + 1] = Interlocked.Increment(ref a[k + 1]); r[k + 2] = Interlocked.Decrement(ref a[k + 2]); r[k + 3] = Interlocked.Exchange(ref a[k + 3], v);
            r[k + 4] = Interlocked.CompareExchange(ref a[k + 4], v, k + 4); r[k + 5] = Interlocked.CompareExchange(ref a[k + 5], v, -7); r[k + 6] = Interlocked.And(ref a[k + 6], v); r[k + 7] = Interlocked.Or(ref a[k + 7], v);
            ru[k] = Interlocked.Add(ref u[k], (uint)v); ru[k + 1] = Interlocked.Increment(ref u[k + 1]); ru[k + 2] = Interlocked.Decrement(ref u[k + 2]); ru[k + 3] = Interlocked.Exchange(ref u[k + 3], (uint)v);
            ru[k + 4] = Interlocked.CompareExchange(ref u[k + 4], (uint)v, (uint)k + 4); ru[k + 5] = Interlocked.CompareExchange(ref u[k + 5], (uint)v, 4000000000u);
            rf[k] = Interlocked.Exchange(ref f[k], v + 0.5f); rf[k + 1] = Interlocked.CompareExchange(ref f[k + 1], v + 0.5f, k + 1f); rf[k + 2] = Interlocked.CompareExchange(ref f[k + 2], v + 0.5f, -7f);
        }

        static void Interlocked64Kernel(Index1D i, ArrayView<long> a, ArrayView<long> r, ArrayView<ulong> u, ArrayView<ulong> ru)
        {
            int k = i * InterlockedCells; long v = (i - 20) * 10000000000L;
            r[k] = Interlocked.Add(ref a[k], v); r[k + 1] = Interlocked.Increment(ref a[k + 1]); r[k + 2] = Interlocked.Decrement(ref a[k + 2]); r[k + 3] = Interlocked.Exchange(ref a[k + 3], v);
            r[k + 4] = Interlocked.CompareExchange(ref a[k + 4], v, k + 4L); r[k + 5] = Interlocked.CompareExchange(ref a[k + 5], v, -7L); r[k + 6] = Interlocked.Read(ref a[k + 6]);
            ru[k] = Interlocked.Add(ref u[k], (ulong)v); ru[k + 1] = Interlocked.Increment(ref u[k + 1]); ru[k + 2] = Interlocked.Decrement(ref u[k + 2]);
            ru[k + 4] = Interlocked.CompareExchange(ref u[k + 4], (ulong)v, (ulong)k + 4UL); ru[k + 6] = Interlocked.Read(ref u[k + 6]);
        }

        static void InterlockedTicketsKernel(Index1D i, ArrayView<int> next, ArrayView<int> tickets) => tickets[i] = Interlocked.Increment(ref next[0]);

        static void InterlockedSame<T>(string name, T[] got, T[] want)
        {
            for (int k = 0; k < got.Length; k++)
                if (!Equals(got[k], want[k])) throw new Exception($"{name}: cell {k % InterlockedCells} of item {k / InterlockedCells} is {got[k]}, on the host {want[k]}");
        }

        [TestMethod]
        public async Task Atomic_Interlocked32_LikeTheHost() => await RunEmulatedTest(async accelerator =>
        {
            const int n = 40; var a = Enumerable.Range(0, n * InterlockedCells).ToArray(); var u = a.Select(x => (uint)x).ToArray(); var f = a.Select(x => (float)x).ToArray();
            var r = new int[a.Length]; var ru = new uint[a.Length]; var rf = new float[a.Length];
            using var da = accelerator.Allocate1D(a); using var dr = accelerator.Allocate1D(r); using var du = accelerator.Allocate1D(u); using var dru = accelerator.Allocate1D(ru); using var df = accelerator.Allocate1D(f); using var drf = accelerator.Allocate1D(rf);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<uint>, ArrayView<uint>, ArrayView<float>, ArrayView<float>>(Interlocked32Kernel)(n, da.View, dr.View, du.View, dru.View, df.View, drf.View);
            using var next = accelerator.Allocate1D(new int[1]); using var tickets = accelerator.Allocate1D<int>(500);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(InterlockedTicketsKernel)(500, next.View, tickets.View);
            await accelerator.SynchronizeAsync();
            for (int i = 0; i < n; i++)
            {
                int k = i * InterlockedCells, v = i - 20;
                r[k] = Interlocked.Add(ref a[k], v); r[k + 1] = Interlocked.Increment(ref a[k + 1]); r[k + 2] = Interlocked.Decrement(ref a[k + 2]); r[k + 3] = Interlocked.Exchange(ref a[k + 3], v);
                r[k + 4] = Interlocked.CompareExchange(ref a[k + 4], v, k + 4); r[k + 5] = Interlocked.CompareExchange(ref a[k + 5], v, -7); r[k + 6] = Interlocked.And(ref a[k + 6], v); r[k + 7] = Interlocked.Or(ref a[k + 7], v);
                ru[k] = Interlocked.Add(ref u[k], (uint)v); ru[k + 1] = Interlocked.Increment(ref u[k + 1]); ru[k + 2] = Interlocked.Decrement(ref u[k + 2]); ru[k + 3] = Interlocked.Exchange(ref u[k + 3], (uint)v);
                ru[k + 4] = Interlocked.CompareExchange(ref u[k + 4], (uint)v, (uint)k + 4); ru[k + 5] = Interlocked.CompareExchange(ref u[k + 5], (uint)v, 4000000000u);
                rf[k] = Interlocked.Exchange(ref f[k], v + 0.5f); rf[k + 1] = Interlocked.CompareExchange(ref f[k + 1], v + 0.5f, k + 1f); rf[k + 2] = Interlocked.CompareExchange(ref f[k + 2], v + 0.5f, -7f);
            }
            InterlockedSame("int, returned", await dr.CopyToHostAsync<int>(), r); InterlockedSame("int, stored", await da.CopyToHostAsync<int>(), a);
            InterlockedSame("uint, returned", await dru.CopyToHostAsync<uint>(), ru); InterlockedSame("uint, stored", await du.CopyToHostAsync<uint>(), u);
            InterlockedSame("float, returned", await drf.CopyToHostAsync<float>(), rf); InterlockedSame("float, stored", await df.CopyToHostAsync<float>(), f);
            var t = await tickets.CopyToHostAsync<int>(); Array.Sort(t);
            for (int i = 0; i < t.Length; i++) if (t[i] != i + 1) throw new Exception($"Increment by 500 items at once returned {t[i]} as number {i}, expected each of 1 to 500 once");
        });

        [TestMethod]
        public async Task Atomic_Interlocked64_LikeTheHost() => await RunEmulatedTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGPU) throw new UnsupportedTestException("WGSL has no 64-bit compare-exchange (the backend refuses it with an error)");
            const int n = 40; var a = Enumerable.Range(0, n * InterlockedCells).Select(x => (long)x).ToArray(); var u = a.Select(x => (ulong)x).ToArray(); var r = new long[a.Length]; var ru = new ulong[a.Length];
            using var da = accelerator.Allocate1D(a); using var dr = accelerator.Allocate1D(r); using var du = accelerator.Allocate1D(u); using var dru = accelerator.Allocate1D(ru);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<long>, ArrayView<ulong>, ArrayView<ulong>>(Interlocked64Kernel)(n, da.View, dr.View, du.View, dru.View);
            await accelerator.SynchronizeAsync();
            for (int i = 0; i < n; i++)
            {
                int k = i * InterlockedCells; long v = (i - 20) * 10000000000L;
                r[k] = Interlocked.Add(ref a[k], v); r[k + 1] = Interlocked.Increment(ref a[k + 1]); r[k + 2] = Interlocked.Decrement(ref a[k + 2]); r[k + 3] = Interlocked.Exchange(ref a[k + 3], v);
                r[k + 4] = Interlocked.CompareExchange(ref a[k + 4], v, k + 4L); r[k + 5] = Interlocked.CompareExchange(ref a[k + 5], v, -7L); r[k + 6] = Interlocked.Read(ref a[k + 6]);
                ru[k] = Interlocked.Add(ref u[k], (ulong)v); ru[k + 1] = Interlocked.Increment(ref u[k + 1]); ru[k + 2] = Interlocked.Decrement(ref u[k + 2]);
                ru[k + 4] = Interlocked.CompareExchange(ref u[k + 4], (ulong)v, (ulong)k + 4UL); ru[k + 6] = Interlocked.Read(ref u[k + 6]);
            }
            InterlockedSame("long, returned", await dr.CopyToHostAsync<long>(), r); InterlockedSame("long, stored", await da.CopyToHostAsync<long>(), a);
            InterlockedSame("ulong, returned", await dru.CopyToHostAsync<ulong>(), ru); InterlockedSame("ulong, stored", await du.CopyToHostAsync<ulong>(), u);
        });
    }
}
