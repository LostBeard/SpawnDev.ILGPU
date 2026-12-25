using System;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // A loop inside one arm of an if, without a store: IfConversion turns small branches into predicates (both arms run, the values are selected), and a loop cannot be turned into a predicate.
    // With `if (c) do { .. } while (..);` the loop starts right behind the branch: the phi at its head has one source in the root and one in the loop, which looked like the phi of a join of the two arms.
    // Small functions of their own (NoInlining), because the size of the block with the branch counts, too, when the other arm is empty.
    public abstract partial class BackendTestBase
    {
        [MethodImpl(MethodImplOptions.NoInlining)]
        static int LoopInThenArm(int c, int x)
        {
            if (c > 0)
            {
                do x = x * 3 >> 2; while (x > 10);
            }
            return x;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int LoopInElseArm(int c, int x)
        {
            if (c <= 0) return x;
            do x >>= 1; while (x > 10);
            return x;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int LoopWithTwoValues(int c, int x)
        {
            int n = 0;
            if (c > 0)
            {
                do { x >>= 1; n++; } while (x > 10);
            }
            return x + n * 1000;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int LoopEnteredAtItsCheck(int c, int x)
        {
            if (c > 0) goto check;
            return x;
        body:
            x = x * 3 >> 2;
        check:
            if (x > 10) goto body;
            return x;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int LoopInAForInAnArm(int c, int x) => c > 0 ? LoopSelectBit(x, c & 7) : -1;

        static int LoopSelectBit(int bits, int index)
        {
            for (int i = 0; i < index; i++) bits &= bits - 1;
            return bits;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int LoopInANestedArm(int c, int x)
        {
            if (c > 0)
            {
                if ((c & 1) != 0)
                {
                    do x = x * 3 >> 2; while (x > 10);
                }
            }
            return x;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        static int LoopBehindAJoin(int c, int x)
        {
            int y = (c & 2) != 0 ? x + c : x * 5;
            if (c > 0)
            {
                do y = y * 3 >> 2; while (y > 10);
            }
            return y;
        }

        static void LoopInBranchKernel(Index1D i, ArrayView<int> d, ArrayView<int> o, int shape)
        {
            int c = d[i * 2], x = d[i * 2 + 1];
            o[i] = shape switch
            {
                0 => LoopInThenArm(c, x),
                1 => LoopInElseArm(c, x),
                2 => LoopWithTwoValues(c, x),
                3 => LoopEnteredAtItsCheck(c, x),
                4 => LoopInAForInAnArm(c, x),
                5 => LoopInANestedArm(c, x),
                _ => LoopBehindAJoin(c, x),
            };
        }

        [TestMethod]
        public async Task IfConversion_LoopInsideABranch() => await RunTest(async accelerator =>
        {
            const int n = 200;
            string[] names = { nameof(LoopInThenArm), nameof(LoopInElseArm), nameof(LoopWithTwoValues), nameof(LoopEnteredAtItsCheck), nameof(LoopInAForInAnArm), nameof(LoopInANestedArm), nameof(LoopBehindAJoin) };
            Func<int, int, int>[] host = { LoopInThenArm, LoopInElseArm, LoopWithTwoValues, LoopEnteredAtItsCheck, LoopInAForInAnArm, LoopInANestedArm, LoopBehindAJoin };
            var data = new int[n * 2];
            for (int i = 0; i < n; i++) { data[i * 2] = i % 11 - 4; data[i * 2 + 1] = i * 7919 % 50000; }
            using var d = accelerator.Allocate1D(data);
            using var o = accelerator.Allocate1D<int>(n);
            var kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(LoopInBranchKernel);
            string wrong = "";
            for (int shape = 0; shape < names.Length; shape++)
            {
                kernel(n, d.View, o.View, shape);
                await accelerator.SynchronizeAsync();
                var got = await o.CopyToHostAsync<int>();
                int count = 0, first = -1;
                for (int i = 0; i < n; i++)
                    if (got[i] != host[shape](data[i * 2], data[i * 2 + 1])) { count++; if (first < 0) first = i; }
                if (count > 0) wrong += $"{names[shape]}: {count} of {n} wrong, e.g. ({data[first * 2]}, {data[first * 2 + 1]}) gives {got[first]}, .NET {host[shape](data[first * 2], data[first * 2 + 1])}. ";
            }
            if (wrong != "") throw new Exception(wrong);
        });
    }
}
