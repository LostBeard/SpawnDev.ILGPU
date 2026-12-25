using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Static readonly fields smaller than 32 bits. A byte or ushort came onto the stack without zero extension (200 was -56 in the next sum), and a char did not compile: the IR had no type for it.
    public abstract partial class BackendTestBase
    {
        public struct SmallStaticsPair { public byte B; public char C; public sbyte S; public ushort U; }

        static class SmallStatics
        {
            // computed, so that the C# compiler cannot put the numbers into the kernel's IL
            public static readonly byte B = byte.Parse("200");
            public static readonly sbyte SB = sbyte.Parse("-56");
            public static readonly ushort U = ushort.Parse("40000");
            public static readonly short S = short.Parse("-25536");
            public static readonly char C = (char)int.Parse("65534");
            public static readonly bool Yes = int.Parse("1") == 1;
            public static readonly SmallStaticsPair Pair = new() { B = byte.Parse("201"), C = (char)int.Parse("65533"), S = sbyte.Parse("-3"), U = ushort.Parse("50000") };
        }

        public struct SmallStaticsResult { public int B, SB, U, S, C, Flags, PairBC, PairSU, Parameter; }

        static SmallStaticsResult SmallStaticsCompute(int a, char c) => new()
        {
            B = SmallStatics.B + a, SB = SmallStatics.SB + a, U = SmallStatics.U + a, S = SmallStatics.S + a, C = SmallStatics.C + a,
            Flags = (SmallStatics.B > a ? 1 : 0) | (SmallStatics.U / 3 > a ? 2 : 0) | (SmallStatics.Yes ? 4 : 0) | (SmallStatics.C >> 8 == a ? 8 : 0) | ((char)a == SmallStatics.C ? 16 : 0),
            PairBC = SmallStatics.Pair.B + SmallStatics.Pair.C + a, PairSU = SmallStatics.Pair.S + SmallStatics.Pair.U + a, Parameter = c + a,
        };

        static void SmallStaticsKernel(Index1D i, ArrayView<int> a, ArrayView<SmallStaticsResult> o, char c) => o[i] = SmallStaticsCompute(a[i], c);

        [TestMethod]
        public async Task StaticReadonly_SmallTypes() => await RunTest(async accelerator =>
        {
            int[] a = { 0, 1, -1, 199, 200, 255, 13333, 65534, -2, 1000000 };
            const char c = (char)0xFFF0;
            using var da = accelerator.Allocate1D(a); using var o = accelerator.Allocate1D<SmallStaticsResult>(a.Length);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<SmallStaticsResult>, char>(SmallStaticsKernel)(a.Length, da.View, o.View, c);
            await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync<SmallStaticsResult>();
            for (int i = 0; i < a.Length; i++)
            {
                var g = got[i]; var w = SmallStaticsCompute(a[i], c);
                if (w.B != 200 + a[i] || w.C != 65534 + a[i] || w.Parameter != 0xFFF0 + a[i]) throw new Exception($"host: a = {a[i]} gives {w.B}, {w.C}, {w.Parameter}");
                void Check(string name, int value, int want) { if (value != want) throw new Exception($"{name} for a = {a[i]}: {value}, host {want}"); }
                Check("byte", g.B, w.B); Check("sbyte", g.SB, w.SB); Check("ushort", g.U, w.U); Check("short", g.S, w.S); Check("char", g.C, w.C); Check("flags", g.Flags, w.Flags);
                Check("byte and char of a struct", g.PairBC, w.PairBC); Check("sbyte and ushort of a struct", g.PairSU, w.PairSU); Check("char parameter", g.Parameter, w.Parameter);
            }
        });
    }
}
