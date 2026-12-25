using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // try with finally in kernels, and what C# compiles to it: using, and foreach with an enumerator that can be disposed of. No exception runs through a kernel, so a finally block is code that runs on
    // the way out of its try block. Before 5.4.100 all of this was refused. Expected values: the same code in .NET.
    public abstract partial class BackendTestBase
    {
        public struct FinallyRange(int end) : IDisposable
        {
            int next = -1;
            public int Disposed;
            public readonly int Current => next;
            public readonly FinallyRange GetEnumerator() => this;
            public bool MoveNext() => ++next < end;
            public void Dispose() => Disposed++;
        }

        // Counts in the memory of the caller how often it is disposed of
        public ref struct FinallyScope : IDisposable
        {
            readonly ref int log;
            readonly int digit;
            public FinallyScope(ref int log, int digit) { this.log = ref log; this.digit = digit; }
            public readonly void Dispose() => log = log * 10 + digit;
        }

        static int FinallySimple(int v) { int s = v; try { s += 2; } finally { s *= 3; } return s; }

        // Three ways out of one try block
        static int FinallyReturns(int v, ref int log)
        {
            try
            {
                log = log * 10 + 1;
                if (v % 3 == 0) return v * 2;
                if (v % 3 == 1) return v + 100;
                log = log * 10 + 2;
            }
            finally { log = log * 10 + (v > 5 ? 3 : 4); }
            return log + v;
        }

        // Ways out through two and three finally blocks, one of them with a loop, a branch and a try block of its own
        static int FinallyNested(int v, ref int log)
        {
            for (int i = 0; i < 4; i++)
            {
                try
                {
                    try
                    {
                        if ((v + i) % 5 == 0) continue;
                        if ((v + i) % 7 == 0) break;
                        if ((v + i) % 11 == 0) return log ^ v;
                        log += i;
                    }
                    finally
                    {
                        for (int k = 0; k < v % 3; k++)
                        {
                            try { if (k == 1) continue; log += 10; }
                            finally { log += log % 2 == 0 ? 1 : 3; }
                        }
                    }
                    log ^= 64;
                }
                finally { log = log * 3 + i; }
            }
            return log + 7;
        }

        static int FinallyUsing(int v, ref int log)
        {
            using var a = new FinallyScope(ref log, 1);
            for (int i = 0; i < 3; i++)
            {
                using var b = new FinallyScope(ref log, 2 + i);
                if (i == v % 4) break;
                using (new FinallyScope(ref log, 7)) { if (v % 5 == i) continue; }
                if (v % 6 == i) return i;
            }
            return 9;
        }

        static int FinallyForeach(int v)
        {
            int s = 0;
            foreach (int i in new FinallyRange(v % 9))
            {
                if (i == 3) continue;
                foreach (int k in new FinallyRange(i)) { if (k == 4) break; s += k * i; }
                if (s > 40) return -s;
                s += i;
            }
            return s;
        }

        static int FinallyInGeneric<T>(T value, int v) where T : struct, IDisposable
        {
            int s = 0;
            using (value) s += v;
            try { while (true) { if (++s % 8 == 0) return s; } }
            finally { s = 0; }
        }

        static int FinallyValue(int v)
        {
            int a = 0, b = 0, c = 0;
            int s = FinallySimple(v) + FinallyReturns(v, ref a) * 3 + FinallyNested(v, ref b) * 5 + FinallyUsing(v, ref c) * 7 + FinallyForeach(v) * 11 + FinallyInGeneric(new FinallyRange(v), v) * 13;
            return s ^ a * 17 ^ b * 19 ^ c * 23;
        }

        static int FinallyLeaves(int v) { int a = 0; return FinallyReturns(v, ref a) + a * 1000; }
        static int FinallyNesting(int v) { int b = 0; return FinallyNested(v, ref b) ^ b * 1000; }
        static int FinallyUsings(int v) { int c = 0; return FinallyUsing(v, ref c) + c * 10; }

        static void FinallyLeavesKernel(Index1D i, ArrayView<int> o, int n) => o[i] = FinallySimple(i) + FinallyLeaves(i) * 3;
        static void FinallyNestingKernel(Index1D i, ArrayView<int> o, int n) => o[i] = FinallyNesting(i);
        static void FinallyUsingsKernel(Index1D i, ArrayView<int> o, int n) => o[i] = FinallyUsings(i);
        static void FinallyForeachKernel(Index1D i, ArrayView<int> o, int n) => o[i] = FinallyForeach(i) + FinallyInGeneric(new FinallyRange(i), i) * 1000;
        static void FinallyValueKernel(Index1D i, ArrayView<int> o, int n) => o[i] = FinallyValue(i);

        // The finally block runs before the kernel goes on to its last store, and with memory of the device
        static void FinallyMemoryKernel(Index1D i, ArrayView<int> o, int n)
        {
            o[i] = 100;
            try { if (i % 2 == 0) return; o[i] = i; }
            finally { o[i] += 5; }
            o[i] *= 2;
        }

        static void FinallyCatchKernel(Index1D i, ArrayView<int> o, int n)
        {
            try { o[i] = 100 / (n - 1); }
            catch (DivideByZeroException) { o[i] = -1; }
        }

        [TestMethod]
        public async Task FinallyBlocks_SeveralWaysOut_LikeDotNet() => await RunTest(async accelerator =>
            await RecordsAgainstDotNet(accelerator, FinallyLeavesKernel, 100, 1, v => FinallySimple(v) + FinallyLeaves(v) * 3, "ways out of a try block at"));

        [TestMethod]
        public async Task FinallyBlocks_Nested_LikeDotNet() => await RunTest(async accelerator => await RecordsAgainstDotNet(accelerator, FinallyNestingKernel, 200, 1, FinallyNesting, "nested try blocks at"));

        [TestMethod]
        public async Task FinallyBlocks_Using_LikeDotNet() => await RunTest(async accelerator => await RecordsAgainstDotNet(accelerator, FinallyUsingsKernel, 100, 1, FinallyUsings, "using at"));

        [TestMethod]
        public async Task FinallyBlocks_ForeachWithDispose_LikeDotNet() => await RunTest(async accelerator =>
            await RecordsAgainstDotNet(accelerator, FinallyForeachKernel, 100, 1, v => FinallyForeach(v) + FinallyInGeneric(new FinallyRange(v), v) * 1000, "foreach at"));

        [TestMethod]
        public async Task FinallyBlocks_AllInOneKernel_LikeDotNet() => await RunTest(async accelerator => await RecordsAgainstDotNet(accelerator, FinallyValueKernel, 300, 1, FinallyValue, "try blocks at"));

        [TestMethod]
        public async Task FinallyBlocks_StoreToMemory() => await RunTest(async accelerator =>
            await RecordsAgainstDotNet(accelerator, FinallyMemoryKernel, 1000, 1, v => v % 2 == 0 ? 105 : (v + 5) * 2, "stores in a finally block at"));

        [TestMethod]
        public async Task FinallyBlocks_CatchIsRefused() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.CPU) throw new UnsupportedTestException("This backend runs kernels as .NET code, with catch.");
            try { await RecordsAgainstDotNet(accelerator, FinallyCatchKernel, 10, 1, _ => -1, "catch at"); }
            catch (Exception e)
            {
                for (Exception? x = e; x != null; x = x.InnerException) if (x is NotSupportedException && x.Message.Contains("cannot catch")) return;
                throw;
            }
            throw new Exception("a kernel with a catch block was not refused");
        });
    }
}
