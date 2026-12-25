using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Kernels with a delegate parameter are written anew for each delegate: its calls become calls of the method itself. Up to 5.4.99 the new kernel kept the short branches of C#, although its other
    // instructions got longer in browsers: a branch target was cut to one byte, and the compiler failed or would have jumped to a wrong place. try with finally, passing the delegate on, switch and generic kernels were not possible either.
    public abstract partial class BackendTestBase
    {
        static int DelegateSquare(int x) => x * x;
        static int DelegateMinusSeven(int x) => x - 7;
        static T DelegateTwice<T>(T x) where T : unmanaged, System.Numerics.INumber<T> => x + x;

        // The first loop is about 100 bytes long, so C# uses a short branch (up to 127 bytes), and much longer in the new kernel: each load of a parameter was six bytes there in browsers (Mono), not one or two
        static void DelegateLongLoopKernel(Index1D i, ArrayView<int> a, ArrayView<int> o, int n, int m, DelegateSpecialization<Func<int, int>> f)
        {
            int s = 0;
            for (int k = 0; k < n; k++) s = s * m + n * m + n * m - n * m * n * m + m * n - m * m * n * n + m * n * m + n * n * n;
            for (int k = 0; k < n; k++)
            {
                if (k == m) { s += n * m + a[(i + n) % n]; continue; }
                s += a[(i + n * m) % n] * n + a[(i + m) % n] * m + a[(i + n + m) % n] * (n + m) + a[(i + n - m) % n] * (n - m) + n * m * k;
                s ^= f.Value(s + n) + m; s += n + m + n * k + m * k;
                if (s > 1 << 24) { s >>= 9; n -= k > 3 ? 0 : 0; }
            }
            m += 3; o[i] = s + m;
        }

        static int DelegateLongLoop(int i, int[] a, int n, int m, Func<int, int> f)
        {
            int s = 0;
            for (int k = 0; k < n; k++) s = s * m + n * m + n * m - n * m * n * m + m * n - m * m * n * n + m * n * m + n * n * n;
            for (int k = 0; k < n; k++)
            {
                if (k == m) { s += n * m + a[(i + n) % n]; continue; }
                s += a[(i + n * m) % n] * n + a[(i + m) % n] * m + a[(i + n + m) % n] * (n + m) + a[(i + n - m) % n] * (n - m) + n * m * k;
                s ^= f(s + n) + m; s += n + m + n * k + m * k;
                if (s > 1 << 24) { s >>= 9; n -= k > 3 ? 0 : 0; }
            }
            m += 3; return s + m;
        }

        static int DelegateApply(int count, DelegateSpecialization<Func<int, int>> f, int x) { for (int k = 0; k < count; k++) x = f.Value(x) % 1000; return x; }
        static int DelegateApplyDirect(Func<int, int> f, int x) => f(x) + DelegateApplyInner(x, f);
        static int DelegateApplyInner(int x, Func<int, int> f) => f(f(x) % 100);

        // The delegate goes through locals, a switch, blocks with finally, and other methods
        static void DelegateEverywhereKernel(Index1D i, ArrayView<int> o, int n, DelegateSpecialization<Func<int, int>> f)
        {
            var g = f; var h = f.Value; int log = 0, s = 0;
            foreach (int k in new FinallyRange(i % 6))
            {
                using var scope = new FinallyScope(ref log, k);
                switch (k)
                {
                    case 0: s += h(i); break;
                    case 1: s += g.Value(i + 1) * 3; break;
                    case 2: s += DelegateApply(3, g, i); break;
                    case 3: s ^= DelegateApplyDirect(h, i % 50); continue;
                    default: s -= f.Value(h(k)); break;
                }
                s += n;
            }
            try { if (i % 7 == 3) { s = -s; return; } s += 5; }
            finally { o[i] = s + log * 3; }
            o[i] += h(2);
        }

        static int DelegateEverywhere(int i, int n, Func<int, int> f)
        {
            int log = 0, s = 0; int limit = i % 6, x = i;
            for (int k = 0; k < limit; k++)
            {
                if (k == 0) s += f(i); else if (k == 1) s += f(i + 1) * 3; else if (k == 2) { for (int j = 0; j < 3; j++) x = f(x) % 1000; s += x; }
                else if (k == 3) s ^= f(i % 50) + f(f(i % 50) % 100); else s -= f(f(k));
                if (k != 3) s += n;
                log = log * 10 + k;
            }
            return i % 7 == 3 ? -s + log * 3 : s + 5 + log * 3 + f(2);
        }

        static void DelegateGenericKernel<T>(Index1D i, ArrayView<T> o, T n, DelegateSpecialization<Func<T, T>> f) where T : unmanaged, System.Numerics.INumber<T> => o[i] = f.Value(o[i] + n) * T.CreateChecked(i.X % 3) + T.One;

        static void DelegateChosenKernel(Index1D i, ArrayView<int> o, DelegateSpecialization<Func<int, int>> f)
        {
            var g = i > 3 ? f.Value : null;
            o[i] = g == null ? 0 : g(i);
        }

        [TestMethod]
        public async Task DelegateKernels_LongLoop_LikeDotNet() => await RunTest(async accelerator =>
        {
            const int count = 40, n = 9, m = 4; var a = new int[n]; for (int i = 0; i < n; i++) a[i] = i * 13 % 31 - 9;
            using var input = accelerator.Allocate1D(a); using var output = accelerator.Allocate1D<int>(count);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int, int, DelegateSpecialization<Func<int, int>>>(DelegateLongLoopKernel);
            foreach (Func<int, int> f in new Func<int, int>[] { DelegateSquare, DelegateMinusSeven })
            {
                kernel(count, input.View, output.View, n, m, new DelegateSpecialization<Func<int, int>>(f)); await accelerator.SynchronizeAsync();
                var got = await output.CopyToHostAsync<int>();
                for (int i = 0; i < count; i++) if (got[i] != DelegateLongLoop(i, a, n, m, f)) throw new Exception($"{f.Method.Name}, thread {i}: {got[i]}, expected {DelegateLongLoop(i, a, n, m, f)}");
            }
        });

        [TestMethod]
        public async Task DelegateKernels_LocalsHelpersAndBlocks_LikeDotNet() => await RunTest(async accelerator =>
        {
            const int count = 100; using var output = accelerator.Allocate1D<int>(count);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int, DelegateSpecialization<Func<int, int>>>(DelegateEverywhereKernel);
            foreach (Func<int, int> f in new Func<int, int>[] { DelegateSquare, DelegateMinusSeven })
            {
                kernel(count, output.View, 11, new DelegateSpecialization<Func<int, int>>(f)); await accelerator.SynchronizeAsync();
                var got = await output.CopyToHostAsync<int>();
                for (int i = 0; i < count; i++) if (got[i] != DelegateEverywhere(i, 11, f)) throw new Exception($"{f.Method.Name}, thread {i}: {got[i]}, expected {DelegateEverywhere(i, 11, f)}");
            }
        });

        [TestMethod]
        public async Task DelegateKernels_Generic_LikeDotNet() => await RunTest(async accelerator =>
        {
            await Check(5, DelegateSquare, DelegateSquare); await Check<int>(5, DelegateTwice<int>, x => x + x); await Check<float>(0.5f, DelegateTwice<float>, x => x + x);
            async Task Check<T>(T n, Func<T, T> f, Func<T, T> host) where T : unmanaged, System.Numerics.INumber<T>
            {
                var data = new T[60]; for (int i = 0; i < data.Length; i++) data[i] = T.CreateChecked(i);
                using var output = accelerator.Allocate1D(data);
                accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<T>, T, DelegateSpecialization<Func<T, T>>>(DelegateGenericKernel)(data.Length, output.View, n, new DelegateSpecialization<Func<T, T>>(f));
                await accelerator.SynchronizeAsync(); var got = await output.CopyToHostAsync<T>();
                for (int i = 0; i < data.Length; i++)
                {
                    T expected = host(data[i] + n) * T.CreateChecked(i % 3) + T.One;
                    if (got[i] != expected) throw new Exception($"{typeof(T).Name}, {f.Method.Name}, thread {i}: {got[i]}, expected {expected}");
                }
            }
        });

        // A delegate that is known only at run time cannot be called on a GPU: a message that says so, not a wrong result
        [TestMethod]
        public async Task DelegateKernels_ChosenAtRunTime_IsRefused() => await RunTest(async accelerator =>
        {
            using var output = accelerator.Allocate1D<int>(10);
            try { accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, DelegateSpecialization<Func<int, int>>>(DelegateChosenKernel)(10, output.View, new DelegateSpecialization<Func<int, int>>(DelegateSquare)); }
            catch (Exception e)
            {
                for (Exception? x = e; x != null; x = x.InnerException) if (x is NotSupportedException && x.Message.Contains(nameof(DelegateChosenKernel))) return;
                throw;
            }
            await accelerator.SynchronizeAsync();
            throw new Exception("a kernel that chooses its delegate at run time was not refused");
        });
    }
}
