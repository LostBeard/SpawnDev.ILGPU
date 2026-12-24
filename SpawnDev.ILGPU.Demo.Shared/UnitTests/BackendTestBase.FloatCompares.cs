using System.Numerics;
using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Every comparison of every pair of NaN, the infinities, both zeros and ordinary numbers, compared with .NET: as it stands, negated, in a branch,
    // and with a constant or a converted integer on one side (no check for NaN is written for those).
    public abstract partial class BackendTestBase
    {
        private static int FloatCompareFlags<T>(T a, T b) where T : unmanaged, INumber<T>
        {
            int flags = 0;
            if (a < b) flags |= 1 << 0;
            if (a <= b) flags |= 1 << 1;
            if (a > b) flags |= 1 << 2;
            if (a >= b) flags |= 1 << 3;
            if (a == b) flags |= 1 << 4;
            if (a != b) flags |= 1 << 5;
            if (!(a < b)) flags |= 1 << 6;
            if (!(a <= b)) flags |= 1 << 7;
            if (!(a > b)) flags |= 1 << 8;
            if (!(a >= b)) flags |= 1 << 9;
            flags |= a < b ? 1 << 10 : 0;
            flags |= a >= b ? 1 << 11 : 0;
            flags |= a == b || a > T.One ? 1 << 12 : 0;
            if (a < T.One) flags |= 1 << 13;
            if (!(a < T.One)) flags |= 1 << 14;
            if (!(T.One >= b)) flags |= 1 << 15;
            if (a == T.Zero) flags |= 1 << 16;
            if (b != T.Zero) flags |= 1 << 17;
            if (a != a) flags |= 1 << 18;
            if (b == b) flags |= 1 << 19;
            return flags;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static int FloatCompareFlagsInAFunction<T>(T a, T b) where T : unmanaged, INumber<T> => FloatCompareFlags(a, b);

        private static int FloatCompareFlagsWithInteger(float a, int number)
        {
            int flags = 0;
            if (a < number) flags |= 1;
            if (!(a < number)) flags |= 2;
            if (!(number <= a)) flags |= 4;
            if (a == number) flags |= 8;
            if (number != a) flags |= 16;
            if (a > (uint)number) flags |= 32;
            if (!((uint)number >= a)) flags |= 64;
            return flags;
        }

        private static void FloatComparesKernel<T>(Index1D index, ArrayView<T> values, ArrayView<int> flags) where T : unmanaged, INumber<T>
        {
            int count = (int)values.Length;
            flags[index] = FloatCompareFlags(values[index / count], values[index % count]);
        }

        private static void FloatComparesInAFunctionKernel<T>(Index1D index, ArrayView<T> values, ArrayView<int> flags) where T : unmanaged, INumber<T>
        {
            int count = (int)values.Length;
            flags[index] = FloatCompareFlagsInAFunction(values[index / count], values[index % count]);
        }

        private static void FloatComparesWithIntegerKernel(Index1D index, ArrayView<float> values, ArrayView<int> flags) =>
            flags[index] = FloatCompareFlagsWithInteger(values[index], index % 3);

        // Values of the small float types go into a function and come out of one.
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static T SmallerOf<T>(T a, T b, bool swap) where T : unmanaged, INumber<T> => (a < b) != swap ? a : b;

        private static void SmallFloatsThroughAFunctionKernel<T>(Index1D index, ArrayView<T> values, ArrayView<T> results) where T : unmanaged, INumber<T>
        {
            int count = (int)values.Length;
            T a = values[index / count], b = values[index % count];
            results[index] = SmallerOf(a, b, index % 2 == 1) + T.One;
        }

        private static async Task CheckThroughAFunction<T>(Accelerator accelerator, T[] values) where T : unmanaged, INumber<T>
        {
            int count = values.Length;
            using var input = accelerator.Allocate1D(values);
            using var output = accelerator.Allocate1D<T>(count * count);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<T>, ArrayView<T>>(SmallFloatsThroughAFunctionKernel)(count * count, input.View, output.View);
            await accelerator.SynchronizeAsync();
            var results = await output.CopyToHostAsync<T>();
            for (int i = 0; i < results.Length; i++)
            {
                T a = values[i / count], b = values[i % count], expected = SmallerOf(a, b, i % 2 == 1) + T.One;
                if (results[i] != expected)
                    throw new Exception($"{typeof(T).Name}, {a} and {b} through a function: {results[i]}, .NET has {expected}");
            }
        }

        // The compiler works these out itself, except where the index comes in.
        private static void FloatComparesOfConstantsKernel(Index1D index, ArrayView<int> flags)
        {
            int result = 0;
            if (index == 0) result = FloatCompareFlags(float.NaN, 1f);
            if (index == 1) result = FloatCompareFlags(1f, float.NaN);
            if (index == 2) result = FloatCompareFlags(float.NaN, float.NaN);
            if (index == 3) result = FloatCompareFlags(-1f, 1f);
            if (index == 4) result = FloatCompareFlags(double.NaN, 1.0);
            if (index == 5) result = FloatCompareFlags(0.5, double.NaN);
            if (index == 6) result = FloatCompareFlags(2.0, 1.0);
            if (index == 7) result = FloatCompareFlagsWithInteger(float.NaN, 1);
            flags[index] = result;
        }

        private static readonly float[] FloatCompareValues =
        {
            float.NaN, -float.NaN, float.PositiveInfinity, float.NegativeInfinity, 0f, -0f, 1f, -1f, 0.5f, 1.5f, -2f, 1024f, 0.0009765625f
        };

        private static async Task CheckFloatCompares<T>(Accelerator accelerator, T[] values) where T : unmanaged, INumber<T>
        {
            int count = values.Length;
            using var input = accelerator.Allocate1D(values);
            using var output = accelerator.Allocate1D<int>(count * count);
            foreach (bool function in new[] { false, true })
            {
                var kernel = function
                    ? accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<T>, ArrayView<int>>(FloatComparesInAFunctionKernel)
                    : accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<T>, ArrayView<int>>(FloatComparesKernel);
                output.MemSetToZero();
                kernel(count * count, input.View, output.View);
                await accelerator.SynchronizeAsync();
                var flags = await output.CopyToHostAsync<int>();
                for (int i = 0; i < flags.Length; i++)
                {
                    T a = values[i / count], b = values[i % count];
                    int expected = FloatCompareFlags(a, b);
                    if (flags[i] != expected)
                        throw new Exception($"{typeof(T).Name} {a} and {b}{(function ? ", in a function" : "")}: flags {Convert.ToString(flags[i], 2)}, " +
                            $".NET has {Convert.ToString(expected, 2)}, different: {Convert.ToString(flags[i] ^ expected, 2)}");
                }
            }
        }

        [TestMethod]
        public async Task FloatCompares_Float_MatchDotNet() => await RunTest(async accelerator =>
            await CheckFloatCompares(accelerator, FloatCompareValues
                .Append(BitConverter.Int32BitsToSingle(0x7F800001)).Append(BitConverter.Int32BitsToSingle(unchecked((int)0xFFFFFFFF)))
                .Append(float.MaxValue).Append(1.17549435E-38f).ToArray()));

        [TestMethod]
        public async Task FloatCompares_Double_MatchDotNet() => await RunTest(async accelerator =>
            await CheckFloatCompares(accelerator, FloatCompareValues.Select(value => (double)value).ToArray()));

        [TestMethod]
        public async Task FloatCompares_Half_MatchDotNet() => await RunTest(async accelerator =>
            await CheckFloatCompares(accelerator, FloatCompareValues.Select(value => (global::ILGPU.Half)value).ToArray()));

        [TestMethod]
        public async Task FloatCompares_BFloat16_MatchDotNet() => await RunTest(async accelerator =>
            await CheckFloatCompares(accelerator, FloatCompareValues.Select(value => (global::ILGPU.BFloat16)value).ToArray()));

        [TestMethod]
        public async Task FloatCompares_Float8E4M3_MatchDotNet() => await RunTest(async accelerator =>
            await CheckFloatCompares(accelerator, FloatCompareValues.Select(value => (global::ILGPU.Float8E4M3)value).ToArray()));

        [TestMethod]
        public async Task FloatCompares_Float8E5M2_MatchDotNet() => await RunTest(async accelerator =>
            await CheckFloatCompares(accelerator, FloatCompareValues.Select(value => (global::ILGPU.Float8E5M2)value).ToArray()));

        [TestMethod]
        public async Task NoInliningHelper_SmallFloatParameters() => await RunTest(async accelerator =>
        {
            float[] values = { 0f, 1f, -1f, 0.5f, 1.5f, -2f, 3f, 8f };
            await CheckThroughAFunction(accelerator, values.Select(value => (global::ILGPU.Half)value).ToArray());
            await CheckThroughAFunction(accelerator, values.Select(value => (global::ILGPU.BFloat16)value).ToArray());
            await CheckThroughAFunction(accelerator, values.Select(value => (global::ILGPU.Float8E4M3)value).ToArray());
            await CheckThroughAFunction(accelerator, values.Select(value => (global::ILGPU.Float8E5M2)value).ToArray());
        });

        [TestMethod]
        public async Task FloatCompares_Constants_MatchDotNet() => await RunTest(async accelerator =>
        {
            int[] expected =
            {
                FloatCompareFlags(float.NaN, 1f), FloatCompareFlags(1f, float.NaN), FloatCompareFlags(float.NaN, float.NaN), FloatCompareFlags(-1f, 1f),
                FloatCompareFlags(double.NaN, 1.0), FloatCompareFlags(0.5, double.NaN), FloatCompareFlags(2.0, 1.0), FloatCompareFlagsWithInteger(float.NaN, 1)
            };
            using var output = accelerator.Allocate1D<int>(expected.Length);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(FloatComparesOfConstantsKernel)(expected.Length, output.View);
            await accelerator.SynchronizeAsync();
            var flags = await output.CopyToHostAsync<int>();
            for (int i = 0; i < flags.Length; i++)
            {
                if (flags[i] != expected[i])
                    throw new Exception($"constants {i}: flags {Convert.ToString(flags[i], 2)}, .NET has {Convert.ToString(expected[i], 2)}, " +
                        $"different: {Convert.ToString(flags[i] ^ expected[i], 2)}");
            }
        });

        [TestMethod]
        public async Task FloatCompares_WithAnInteger_MatchDotNet() => await RunTest(async accelerator =>
        {
            var values = FloatCompareValues.SelectMany(value => new[] { value, value, value }).ToArray();
            using var input = accelerator.Allocate1D(values);
            using var output = accelerator.Allocate1D<int>(values.Length);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<int>>(FloatComparesWithIntegerKernel)(values.Length, input.View, output.View);
            await accelerator.SynchronizeAsync();
            var flags = await output.CopyToHostAsync<int>();
            for (int i = 0; i < flags.Length; i++)
            {
                int expected = FloatCompareFlagsWithInteger(values[i], i % 3);
                if (flags[i] != expected)
                    throw new Exception($"{values[i]} and {i % 3}: flags {Convert.ToString(flags[i], 2)}, .NET has {Convert.ToString(expected, 2)}");
            }
        });
    }
}
