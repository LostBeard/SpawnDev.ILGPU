using System;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Values that C# turns into objects on the way: type tests in generic code (x is int i), null tests of a type parameter, Enum.HasFlag, hash codes of tuples. Kernels have no objects:
    // the compiler decides these tests itself. Boxing left nothing on the evaluation stack before, so such a kernel ended in an internal error. Expected values: the same code in .NET.
    public abstract partial class BackendTestBase
    {
        [Flags] public enum BoxFlags { None, A = 1, B = 2, C = 4, Top = int.MinValue }
        [Flags] public enum BoxFlagsByte : byte { None, A = 1, B = 2, Top = 128 }
        [Flags] public enum BoxFlagsLong : long { None, A = 1, High = 1L << 40 }

        static int BoxTypeOf<T>(T value) where T : unmanaged
        {
            if (value is int i) return i + 1;
            if (value is float f && f > 3) return (int)(f * 2);
            if (value is byte or short) return 7;
            if (value is BoxFlags flags) return (int)flags + 100;
            if (value is RecordPoint { X: > 2 } p) return p.X * 10 + p.Y;
            return value is IEquatable<long> ? 8 : (object)value is null ? 9 : value is not IComparable ? 10 : 11;
        }

        static T BoxAdd<T>(T a, int b) where T : unmanaged => a switch { int i => (T)(object)(i + b), float f => (T)(object)(f + b * 0.5f), long l => (T)(object)(l * b), _ => a };

        static int BoxTypes(int v) => BoxTypeOf(v) + BoxTypeOf(v * 0.5f) * 3 + BoxTypeOf((byte)v) * 5 + BoxTypeOf((BoxFlags)v) * 7 + BoxTypeOf(new RecordPoint(v, 3)) * 11 + BoxTypeOf((long)v) * 13 + BoxTypeOf((double)v) * 17
            + BoxAdd(v, 4) * 19 + (int)(BoxAdd(v * 1.5f, 3) * 2) * 23 + (int)BoxAdd((long)v, 9) * 29 + BoxAdd((short)v, 2) * 31;

        static int BoxFlagTests(int v)
        {
            var a = (BoxFlags)(v % 8 | (v % 3 == 0 ? int.MinValue : 0)); var b = (BoxFlagsByte)(v * 37); var c = (BoxFlagsLong)((long)v << 38 | (uint)(v & 1));
            return (a.HasFlag(BoxFlags.B) ? 1 : 0) | (a.HasFlag(BoxFlags.A | BoxFlags.C) ? 2 : 0) | (a.HasFlag(BoxFlags.Top) ? 4 : 0) | (a.HasFlag(BoxFlags.None) ? 8 : 0)
                | (b.HasFlag(BoxFlagsByte.Top) ? 16 : 0) | (b.HasFlag(BoxFlagsByte.A | BoxFlagsByte.B) ? 32 : 0) | (c.HasFlag(BoxFlagsLong.High) ? 64 : 0) | (c.HasFlag(BoxFlagsLong.High | BoxFlagsLong.A) ? 128 : 0);
        }

        static int BoxTupleHash(int v) => (v, v * 0.5f, (byte)v).GetHashCode() ^ HashCode.Combine(v, 3L * v);

        // Exceptions in kernels: the method that throws ends with the default value of its type, everything before it has happened
        static int ThrowChecked(int v, ref int log)
        {
            log |= 1;
            if (v % 5 == 0) { log |= 2; throw new ArgumentOutOfRangeException(nameof(v), $"{v} of {log:X} is {(v > 10 ? "large" : "small")}"); }
            if (v % 5 == 1) { log |= 4; throw new InvalidOperationException($"{v} is wrong"); }
            log |= 8;
            return v % 7 == 0 ? throw new ArgumentException("seven") : v * 3;
        }

        static float ThrowGeneric<T>(T value) where T : unmanaged => typeof(T) == typeof(int) ? (int)(object)value : typeof(T) == typeof(float) ? (float)(object)value : throw new NotSupportedException($"{typeof(T)} is not supported");

        static void ThrowVoid(int v, ref int sum)
        {
            ArgumentOutOfRangeException.ThrowIfNegative(v);
            if (v % 3 == 1) throw new NotSupportedException();
            sum += v;
        }

        static void ThrowKernel(Index1D i, ArrayView<int> o, int n)
        {
            int log = 0, sum = 0;
            int value = ThrowChecked(i, ref log);
            for (int k = 0; k < n; ++k) ThrowVoid(i + k, ref sum);
            o[i] = value + (log << 10) + (sum << 16) + (int)(ThrowGeneric(i.X) + ThrowGeneric(i * 2f) + ThrowGeneric((long)i.X));
        }

        static int ThrowExpected(int i)
        {
            int log = 1 | (i % 5 == 0 ? 2 : i % 5 == 1 ? 4 : 8), sum = 0;
            int value = i % 5 < 2 || i % 7 == 0 ? 0 : i * 3;
            for (int k = 0; k < 4; ++k) sum += (i + k) % 3 == 1 ? 0 : i + k;
            return value + (log << 10) + (sum << 16) + i * 3;
        }

        static void BoxTypesKernel(Index1D i, ArrayView<int> o, int n) => o[i] = BoxTypes(i);
        static void BoxFlagsKernel(Index1D i, ArrayView<int> o, int n) => o[i] = BoxFlagTests(i);
        static void BoxTupleHashKernel(Index1D i, ArrayView<int> o, int n) => o[i] = BoxTupleHash(i);

        [TestMethod]
        public async Task Boxing_TypeTestsInGenericCode() => await RunTest(async accelerator => await RecordsAgainstDotNet(accelerator, BoxTypesKernel, 100, 1, BoxTypes, "types of"));

        [TestMethod]
        public async Task Boxing_ThrowEndsTheMethod() => await RunTest(async accelerator =>
        {
            // With assertions a throw is one that fails
            if (accelerator.Context.Properties.EnableAssertions) throw new UnsupportedTestException("The context has assertions.");
            await RecordsAgainstDotNet(accelerator, ThrowKernel, 60, 4, ThrowExpected, "throw at");
        });

        [TestMethod]
        public async Task Boxing_EnumHasFlag() => await RunTest(async accelerator => await RecordsAgainstDotNet(accelerator, BoxFlagsKernel, 100, 1, BoxFlagTests, "flags of"));

        [TestMethod]
        public async Task Boxing_HashCodesOfTuples() => await RunTest(async accelerator => await RecordsAgainstDotNet(accelerator, BoxTupleHashKernel, 100, 1, BoxTupleHash, "hash code of the tuple"));
    }
}
