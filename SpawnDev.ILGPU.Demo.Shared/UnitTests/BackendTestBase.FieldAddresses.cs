using System;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // `item.Total += Work(x)` takes the address of the field first, then runs Work, then stores. With a loop or a branch in
    // Work the address is made in one block and used in another. WGSL's `let` ends with its block: in kernels with a goto
    // into a loop the shader did not compile ("no definition in scope") for a field of a local struct
    // (LocalStructFields_InALoopWithTwoEntries, RandomControlFlow).
    public abstract partial class BackendTestBase
    {
        public struct FieldAddressInner { public int P; public long Q; }
        public struct FieldAddressItem { public int A; public long B; public float C; public FieldAddressInner In; public int D; public byte E; public double F; }

        // a loop with a break: stays control flow on every backend
        private static int FieldAddressWork(int x)
        {
            int sum = 0;
            for (int k = 0; k < (x & 7) + 1; k++)
            {
                sum = sum * 3 + (x ^ k);
                if ((sum & 64) != 0) break;
            }
            return sum;
        }

        private static void FieldAddressChange(ref FieldAddressItem item, int x)
        {
            item.A += FieldAddressWork(x);
            item.B += FieldAddressWork(x + 1) * 0x100000001L;
            item.C += FieldAddressWork(x + 2) & 1023;
            item.In.P ^= FieldAddressWork(x + 3);
            item.In.Q -= FieldAddressWork(x + 4);
            item.E += (byte)FieldAddressWork(x + 5);
            item.F += FieldAddressWork(x + 6) & 1023;
            ref int d = ref item.D;
            for (int k = 0; k < (x & 3); k++)
            {
                if ((d & 1) == 0) d += FieldAddressWork(k); else d ^= x;
            }
        }

        private static void FieldAddressBufferKernel(Index1D i, ArrayView<FieldAddressItem> items) => FieldAddressChange(ref items[i], i);

        private static void FieldAddressLocalKernel(Index1D i, ArrayView<FieldAddressItem> items)
        {
            var item = items[i];
            for (int k = 0; k < (i & 1) + 1; k++) FieldAddressChange(ref item, i + k);
            items[i] = item;
        }

        // The struct is the first parameter of a function: WGSL's writer took its fields for those of the kernel's index
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static int FieldAddressFunction(ref FieldAddressItem item, int x)
        {
            var own = item;
            FieldAddressChange(ref item, x);
            for (int k = 0; k < (x & 1) + 1; k++) FieldAddressChange(ref own, x + k);
            return own.A ^ (int)own.B ^ own.In.P ^ (int)own.In.Q ^ own.D ^ own.E;
        }

        private static void FieldAddressFunctionKernel(Index1D i, ArrayView<FieldAddressItem> items)
        {
            var item = items[i];
            item.D ^= FieldAddressFunction(ref item, i);
            items[i] = item;
        }

        private async Task FieldAddressCheck(Accelerator accelerator, Action<Index1D, ArrayView<FieldAddressItem>> kernel, Action<FieldAddressItem[], int> expected)
        {
            const int N = 256;
            var items = new FieldAddressItem[N];
            for (int i = 0; i < N; i++)
                items[i] = new FieldAddressItem { A = i, B = i * 0x700000001L, C = i * 0.5f, D = i * 7, In = new FieldAddressInner { P = -i, Q = ~(long)i }, E = (byte)(i * 3), F = i * 0.25 };
            using var buffer = accelerator.Allocate1D(items);
            accelerator.LoadAutoGroupedStreamKernel(kernel)(N, buffer.View);
            await accelerator.SynchronizeAsync();
            var got = await buffer.CopyToHostAsync<FieldAddressItem>();
            for (int i = 0; i < N; i++)
            {
                expected(items, i);
                var (g, w) = (got[i], items[i]);
                if (g.A != w.A || g.B != w.B || g.C != w.C || g.D != w.D || g.In.P != w.In.P || g.In.Q != w.In.Q || g.E != w.E || g.F != w.F)
                    throw new Exception($"item {i}: ({g.A}, {g.B}, {g.C}, {g.In.P}, {g.In.Q}, {g.D}, {g.E}, {g.F}), expected ({w.A}, {w.B}, {w.C}, {w.In.P}, {w.In.Q}, {w.D}, {w.E}, {w.F})");
            }
        }

        [TestMethod]
        public async Task FieldAddress_OfABufferElement_UsedInALaterBlock() => await RunTest(async accelerator =>
        {
            if (accelerator.AcceleratorType == AcceleratorType.WebGL)
                throw new UnsupportedTestException("WebGL stores a struct element from one place only");
            await FieldAddressCheck(accelerator, FieldAddressBufferKernel, (items, i) => FieldAddressChange(ref items[i], i));
        });

        [TestMethod]
        public async Task FieldAddress_OfALocalStruct_UsedInALaterBlock() => await RunTest(async accelerator =>
            await FieldAddressCheck(accelerator, FieldAddressLocalKernel, (items, i) =>
            {
                for (int k = 0; k < (i & 1) + 1; k++) FieldAddressChange(ref items[i], i + k);
            }));

        [TestMethod]
        public async Task FieldAddress_InAFunction_UsedInALaterBlock() => await RunTest(async accelerator =>
            await FieldAddressCheck(accelerator, FieldAddressFunctionKernel, (items, i) => items[i].D ^= FieldAddressFunction(ref items[i], i)));
    }
}
