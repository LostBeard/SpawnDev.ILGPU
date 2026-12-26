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
            if (accelerator.AcceleratorType == AcceleratorType.CPU)
            {
                // This backend runs the kernel as .NET code: its exception arrives here
                try { await RecordsAgainstDotNet(accelerator, ThrowKernel, 60, 4, ThrowExpected, "throw at"); }
                catch (Exception e) when (e is ArgumentException or InvalidOperationException or NotSupportedException or AggregateException) { return; }
                throw new Exception("no exception on the CPU backend");
            }
            await RecordsAgainstDotNet(accelerator, ThrowKernel, 60, 4, ThrowExpected, "throw at");
            await RecordsAgainstDotNet(accelerator, ThrowKernel, 5000, 4, ThrowExpected, "throw at");
        });

        [TestMethod]
        public async Task Boxing_EnumHasFlag() => await RunTest(async accelerator => await RecordsAgainstDotNet(accelerator, BoxFlagsKernel, 100, 1, BoxFlagTests, "flags of"));

        [TestMethod]
        public async Task Boxing_HashCodesOfTuples() => await RunTest(async accelerator => await RecordsAgainstDotNet(accelerator, BoxTupleHashKernel, 100, 1, BoxTupleHash, "hash code of the tuple"));

        // Code of .NET itself that is full of type tests and checks: the generic numbers, Nullable<T>.Value, Convert, and spans over stackalloc
        static T NumberSum<T>(int v) where T : System.Numerics.INumber<T>
        {
            T s = T.Zero;
            for (int i = 0; i < 4; i++) s += T.CreateChecked(i + v % 7) * T.One;
            return s > T.CreateChecked(20) ? s - T.One : T.Max(s, T.CreateTruncating(9));
        }

        static TTo NumberConvert<TFrom, TTo>(int v) where TFrom : System.Numerics.INumber<TFrom> where TTo : System.Numerics.INumber<TTo> => TTo.CreateSaturating(TFrom.CreateSaturating(v));

        static int NumberBits<T>(T v) where T : System.Numerics.IBinaryInteger<T> => int.CreateTruncating(T.PopCount(v)) + int.CreateTruncating(T.LeadingZeroCount(v)) * 100 + int.CreateTruncating(T.TrailingZeroCount(v)) * 10000;

        static int NumberValue(int v) => (int)NumberSum<float>(v) + NumberSum<int>(v) * 3 + (int)NumberSum<long>(v) * 5 + NumberConvert<short, int>(v * 1000) * 7 + (int)NumberConvert<int, float>(v) * 11 + NumberConvert<int, byte>(v * 9 - 200) * 13
            + NumberBits((uint)v * 2654435761u) + NumberBits(v * 77777 + 1) + NumberBits((ulong)v << 33 | 5) + Convert.ToInt32(v * 0.5f) * 17 + Convert.ToByte(v) * 19;

        static int SpanValue(int v)
        {
            int? some = v % 3 == 0 ? null : v; Span<int> a = stackalloc int[8]; Span<float> b = stackalloc float[] { v, 2, 3.5f };
            for (int i = 0; i < a.Length; i++) a[i] = i * v + (some.HasValue ? some.Value * 2 : -5);
            float sum = 0; foreach (float x in b) sum = sum * 10 + x;
            return a[v % 8] + a[7] * 3 + (int)(sum * 2) + b.Length;
        }

        static void NumberKernel(Index1D i, ArrayView<int> o, int n) => o[i] = NumberValue(i);
        static void SpanKernel(Index1D i, ArrayView<int> o, int n) => o[i] = SpanValue(i);

        [TestMethod]
        public async Task Boxing_GenericNumbers_LikeDotNet() => await RunTest(async accelerator => await RecordsAgainstDotNet(accelerator, NumberKernel, 100, 1, NumberValue, "generic numbers of"));

        [TestMethod]
        public async Task Boxing_SpansAndNullables_LikeDotNet() => await RunTest(async accelerator => await RecordsAgainstDotNet(accelerator, SpanKernel, 100, 1, SpanValue, "spans at"));
    }
}
