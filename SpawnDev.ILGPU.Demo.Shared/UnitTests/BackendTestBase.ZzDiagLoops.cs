using System;
using System.Linq;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    public abstract partial class BackendTestBase
    {
        public interface IDiagLoop { int Run(int w, int h); }
        public struct DiagL0 : IDiagLoop { public int Run(int w, int h) => CountedLoop0(h); }
        public struct DiagL1 : IDiagLoop { public int Run(int w, int h) => CountedLoop1(h); }
        public struct DiagL2 : IDiagLoop { public int Run(int w, int h) => CountedLoop2(h); }
        public struct DiagL3 : IDiagLoop { public int Run(int w, int h) => CountedLoop3(h); }
        public struct DiagL4 : IDiagLoop { public int Run(int w, int h) => CountedLoop4(h); }
        public struct DiagL5 : IDiagLoop { public int Run(int w, int h) => CountedLoop5(h); }
        public struct DiagL6 : IDiagLoop { public int Run(int w, int h) => CountedLoop6(h); }
        public struct DiagL7 : IDiagLoop { public int Run(int w, int h) => CountedLoop7(h); }
        public struct DiagL8 : IDiagLoop { public int Run(int w, int h) => CountedLoop8(h); }
        public struct DiagL9 : IDiagLoop { public int Run(int w, int h) => CountedLoop9(h); }
        public struct DiagL10 : IDiagLoop { public int Run(int w, int h) => CountedLoop10(h); }
        public struct DiagL11 : IDiagLoop { public int Run(int w, int h) => CountedLoop11(h); }
        public struct DiagSA : IDiagLoop { public int Run(int w, int h) { switch (w) { case 0: return CountedLoop0(h); case 1: return CountedLoop1(h); case 2: return CountedLoop2(h); default: return CountedLoop3(h); } } }
        public struct DiagSB : IDiagLoop { public int Run(int w, int h) { switch (w) { case 0: return CountedLoop4(h); case 1: return CountedLoop5(h); default: return CountedLoop6(h); } } }
        public struct DiagSC : IDiagLoop { public int Run(int w, int h) { switch (w) { case 0: return CountedLoop8(h); case 1: return CountedLoop9(h); case 2: return CountedLoop10(h); default: return CountedLoop11(h); } } }
        public struct DiagSD : IDiagLoop { public int Run(int w, int h) { switch (w) { case 0: return CountedLoop7(h); default: return CountedLoop0(h); } } }
        public struct DiagSE : IDiagLoop { public int Run(int w, int h) { switch (w) { case 0: return CountedLoop6(h); default: return CountedLoop7(h); } } }
        public struct DiagSF : IDiagLoop { public int Run(int w, int h) { switch (w) { case 0: return CountedLoop4(h); case 1: return CountedLoop5(h); case 2: return CountedLoop6(h); default: return CountedLoop7(h); } } }
        public struct DiagSG : IDiagLoop { public int Run(int w, int h) { switch (w) { case 0: return CountedLoop0(h); case 1: return CountedLoop1(h); case 2: return CountedLoop2(h); case 3: return CountedLoop3(h); case 4: return CountedLoop4(h); case 5: return CountedLoop5(h); case 6: return CountedLoop6(h); default: return CountedLoop7(h); } } }
        public struct DiagSH : IDiagLoop { public int Run(int w, int h) { switch (w) { case 0: return CountedLoop4(h); case 1: return CountedLoop5(h); case 2: return CountedLoop6(h); case 3: return CountedLoop7(h); case 4: return CountedLoop8(h); case 5: return CountedLoop9(h); case 6: return CountedLoop10(h); default: return CountedLoop11(h); } } }
        static void DiagKernel<T>(Index1D i, ArrayView<int> h, ArrayView<int> o, int cases) where T : struct, IDiagLoop => o[i] = default(T).Run(i % cases, h[i / cases]);

        [TestMethod]
        public async Task ZzDiag_Loops() => await RunEmulatedTest(async accelerator =>
        {
            int[] seeds = { 0, 1, -7, 123456789 }; string text = "";
            using var h = accelerator.Allocate1D(seeds);
            async Task One<T>(string name, int cases) where T : struct, IDiagLoop
            {
                using var o = accelerator.Allocate1D<int>(seeds.Length * cases); string line = "";
                try { accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(DiagKernel<T>)((int)o.Length, h.View, o.View, cases); await accelerator.SynchronizeAsync(); }
                catch (Exception e) { Console.WriteLine($"DIAG {name}: {e.GetBaseException().GetType().Name} {e.GetBaseException().Message}"); text += name + " "; return; }
                var got = await o.CopyToHostAsync<int>();
                for (int i = 0; i < got.Length; i++) { int w = default(T).Run(i % cases, seeds[i / cases]); if (got[i] != w) line += $" [{i % cases}, {seeds[i / cases]}] {got[i]}, C# {w};"; }
                Console.WriteLine($"DIAG {name}: {(line == "" ? "right" : line)}"); if (line != "") text += name + " ";
            }
            await One<DiagL0>("loop 0", 1);
            await One<DiagL1>("loop 1", 1);
            await One<DiagL2>("loop 2", 1);
            await One<DiagL3>("loop 3", 1);
            await One<DiagL4>("loop 4", 1);
            await One<DiagL5>("loop 5", 1);
            await One<DiagL6>("loop 6", 1);
            await One<DiagL7>("loop 7", 1);
            await One<DiagL8>("loop 8", 1);
            await One<DiagL9>("loop 9", 1);
            await One<DiagL10>("loop 10", 1);
            await One<DiagL11>("loop 11", 1);
            await One<DiagSA>("loops 0 1 2 3", 4);
            await One<DiagSB>("loops 4 5 6", 3);
            await One<DiagSC>("loops 8 9 10 11", 4);
            await One<DiagSD>("loops 7 0", 2);
            await One<DiagSE>("loops 6 7", 2);
            await One<DiagSF>("loops 4 5 6 7", 4);
            await One<DiagSG>("loops 0 1 2 3 4 5 6 7", 8);
            await One<DiagSH>("loops 4 5 6 7 8 9 10 11", 8);
            if (text != "") throw new Exception(text);
        });
    }
}
