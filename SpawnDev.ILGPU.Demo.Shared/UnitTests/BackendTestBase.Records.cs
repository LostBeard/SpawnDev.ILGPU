using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.UnitTesting;

namespace SpawnDev.ILGPU.Demo.Shared.UnitTests
{
    // Record structures and value tuples compared in kernels. C# compares the fields of a record with EqualityComparer<T>.Default, .NET the items of a tuple too: an object with virtual
    // methods, which kernels do not have, so every == of a record was refused. Expected values: the same code in .NET.
    public abstract partial class BackendTestBase
    {
        public enum RecordKind : byte { None, Small, Large = 200 }
        public enum RecordSide { Left = -1, Middle, Right }
        public readonly record struct RecordPoint(int X, int Y);
        public record struct RecordItem(float Weight, RecordKind Kind, RecordPoint At, long Id);
        public readonly record struct RecordSmall(byte A, short B, RecordSide Side, uint U);
        public struct RecordPlain { public int A; }
        public readonly record struct RecordHoldsPlain(int Id, RecordPlain Plain);

        static RecordItem RecordOf(int v) => new RecordItem(v % 5 == 4 ? float.NaN : v % 3 - 0.5f, v % 2 == 0 ? RecordKind.Large : RecordKind.Small, new RecordPoint(v % 4, v / 8), v % 6 * 5_000_000_000L);
        static RecordSmall SmallRecordOf(int v) => new RecordSmall((byte)(v % 3 + 254), (short)(v % 2 - 1), (RecordSide)(v % 3 - 1), (uint)(v % 2) * 3_000_000_000u);

        static int RecordsEqualValue(int a, int b)
        {
            var x = RecordOf(a); var y = RecordOf(b); var s = SmallRecordOf(a); var t = SmallRecordOf(b);
            return (x == y ? 1 : 0) | (x != y ? 2 : 0) | (x.At.Equals(y.At) ? 4 : 0) | (s == t ? 8 : 0)
                | ((x.Weight, x.Id).Equals((y.Weight, y.Id)) ? 16 : 0) | ((s.A, s.Side, x.At).Equals((t.A, t.Side, y.At)) ? 32 : 0)
                | (EqualityComparer<uint>.Default.Equals(s.U, t.U) ? 64 : 0) | (x with { Id = y.Id } == y with { Weight = x.Weight } ? 128 : 0);
        }

        static int RecordsOrderValue(int a, int b)
        {
            var x = RecordOf(a); var y = RecordOf(b); var s = SmallRecordOf(a); var t = SmallRecordOf(b);
            int o = (s.B, x.Id, s.U).CompareTo((t.B, y.Id, t.U)), p = Comparer<RecordSide>.Default.Compare(s.Side, t.Side), q = Comparer<float>.Default.Compare(x.Weight, y.Weight), r = Comparer<RecordKind>.Default.Compare(x.Kind, y.Kind);
            return (o < 0 ? 0 : o > 0 ? 2 : 1) + (p < 0 ? 0 : p > 0 ? 2 : 1) * 3 + (q < 0 ? 0 : q > 0 ? 2 : 1) * 9 + (r < 0 ? 0 : r > 0 ? 2 : 1) * 27;
        }

        static void RecordsEqualKernel(Index1D i, ArrayView<int> o, int n) => o[i] = RecordsEqualValue(i / n, i % n);
        static void RecordsOrderKernel(Index1D i, ArrayView<int> o, int n) => o[i] = RecordsOrderValue(i / n, i % n);
        static void RecordsHashKernel(Index1D i, ArrayView<int> o, int n) => o[i] = i % 2 == 0 ? RecordOf(i / 2).GetHashCode() : SmallRecordOf(i / 2).GetHashCode();
        static void RecordsPlainKernel(Index1D i, ArrayView<int> o, int n) => o[i] = new RecordHoldsPlain(i, default) == new RecordHoldsPlain(n, default) ? 1 : 0;

        static void RecordsFindKernel(Index1D i, ArrayView<RecordPoint> points, ArrayView<int> o, RecordPoint wanted)
        {
            o[i] = -1;
            for (int k = 0; k < points.IntLength; k++) if (points[k] == wanted with { X = wanted.X + i }) { o[i] = k; break; }
        }

        static async Task RecordsAgainstDotNet(Accelerator accelerator, Action<Index1D, ArrayView<int>, int> kernel, int count, int n, Func<int, int> expected, string what)
        {
            using var o = accelerator.Allocate1D<int>(count);
            accelerator.LoadAutoGroupedStreamKernel(kernel)(count, o.View, n); await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync<int>();
            for (int i = 0; i < count; i++) if (got[i] != expected(i)) throw new Exception($"{what} {i / n}, {i % n}: the kernel gives {got[i]}, .NET {expected(i)}");
        }

        [TestMethod]
        public async Task Records_AndTuples_AreEqual_LikeDotNet() => await RunTest(async accelerator =>
        {
            const int n = 40;
            await RecordsAgainstDotNet(accelerator, RecordsEqualKernel, n * n, n, i => RecordsEqualValue(i / n, i % n), "equality of");
            if (RecordsEqualValue(4, 4) != (1 | 4 | 8 | 16 | 32 | 64 | 128)) throw new Exception("host: a record with NaN equals itself");
            var points = new RecordPoint[50]; for (int i = 0; i < points.Length; i++) points[i] = new RecordPoint(i * 7 % 50, 3);
            using var p = accelerator.Allocate1D(points); using var o = accelerator.Allocate1D<int>(60);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<RecordPoint>, ArrayView<int>, RecordPoint>(RecordsFindKernel)(60, p.View, o.View, new RecordPoint(0, 3)); await accelerator.SynchronizeAsync();
            var got = await o.CopyToHostAsync<int>();
            for (int i = 0; i < 60; i++) { int want = Array.IndexOf(points, new RecordPoint(i, 3)); if (got[i] != want) throw new Exception($"point {i} found at {got[i]}, expected {want}"); }
        });

        [TestMethod]
        public async Task Records_AndTuples_AreOrdered_LikeDotNet() => await RunTest(async accelerator =>
        {
            const int n = 40;
            await RecordsAgainstDotNet(accelerator, RecordsOrderKernel, n * n, n, i => RecordsOrderValue(i / n, i % n), "order of");
        });

        [TestMethod]
        public async Task Records_HashCodes_LikeDotNet() => await RunTest(async accelerator =>
            await RecordsAgainstDotNet(accelerator, RecordsHashKernel, 200, 2, i => i % 2 == 0 ? RecordOf(i / 2).GetHashCode() : SmallRecordOf(i / 2).GetHashCode(), "hash code of"));

        [TestMethod]
        public async Task Records_WithAStructureThatCannotBeCompared_AreRefused() => await RunTest(async accelerator =>
        {
            using var o = accelerator.Allocate1D<int>(4);
            try { accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int>(RecordsPlainKernel)(4, o.View, 2); await accelerator.SynchronizeAsync(); }
            catch (Exception e)
            {
                for (Exception? x = e; x != null; x = x.InnerException) if (x is NotSupportedException && x.Message.Contains(nameof(RecordPlain)) && x.Message.Contains("IEquatable")) return;
                throw new Exception($"refused with another message: {e}");
            }
            throw new Exception("a structure without IEquatable was compared");
        });

        // Structures whose fields .NET places where it likes: LayoutKind.Auto, DateTime, and the variables that a local function shares with the method around it
        [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Auto)]
        public struct AutoFields { public byte Small; public float Number; public short Middle; public int Whole; public byte Last; }

        static int AutoLocalFunction(int v, int n)
        {
            int sum = 0; float scale = 1.5f; byte small = (byte)(v * 3);
            int Add(int k) { sum += k * small; scale += 0.5f; return sum & 1; }
            int odd = 0;
            for (int i = 0; i < n; i++) odd += Add(i + v);
            return sum + (int)(scale * 2) * 1000 + odd * 100000;
        }

        static void AutoLocalFunctionKernel(Index1D i, ArrayView<int> o, int n) => o[i] = AutoLocalFunction(i, n);

        static AutoFields AutoChange(AutoFields f, int i) => new AutoFields { Small = f.Last, Number = f.Number * 2 + f.Small, Middle = (short)(f.Middle - f.Whole), Whole = f.Whole * 3 + i, Last = (byte)(f.Small + f.Middle) };

        static void AutoFieldsKernel(Index1D i, ArrayView<AutoFields> a, ArrayView<AutoFields> b) => b[i] = AutoChange(a[i], i);

        static int AutoTime(DateTime t, DateTime other) => t.Year * 1000 + t.DayOfYear + (int)t.DayOfWeek * 10000000 + (t > other ? 100000000 : 0);

        static void AutoTimeKernel(Index1D i, ArrayView<DateTime> times, ArrayView<int> o, DateTime other) { o[i] = AutoTime(times[i], other); times[i] = times[i].AddTicks(864000000000L * i); }

        [TestMethod]
        public async Task Records_AutomaticLayouts_LikeDotNet() => await RunTest(async accelerator =>
        {
            await RecordsAgainstDotNet(accelerator, AutoLocalFunctionKernel, 50, 5, i => AutoLocalFunction(i, 5), "local function at");
            const int n = 40;
            var fields = new AutoFields[n]; var times = new DateTime[n]; var other = new DateTime(2024, 2, 29, 12, 0, 0);
            for (int i = 0; i < n; i++)
            {
                fields[i] = new AutoFields { Small = (byte)(i * 7), Number = i * 0.25f - 3, Middle = (short)(i * 901 - 20000), Whole = i * 1234567, Last = (byte)(255 - i) };
                times[i] = new DateTime(1990 + i * 2, 1 + i % 12, 1 + i % 28, i % 24, i % 60, 1);
            }
            using var a = accelerator.Allocate1D(fields); using var b = accelerator.Allocate1D<AutoFields>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<AutoFields>, ArrayView<AutoFields>>(AutoFieldsKernel)(n, a.View, b.View); await accelerator.SynchronizeAsync();
            var got = await b.CopyToHostAsync<AutoFields>();
            for (int i = 0; i < n; i++) if (!got[i].Equals(AutoChange(fields[i], i))) throw new Exception($"fields {i}: {got[i].Small} {got[i].Number} {got[i].Middle} {got[i].Whole} {got[i].Last} are wrong");
            using var t = accelerator.Allocate1D(times); using var o = accelerator.Allocate1D<int>(n);
            accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<DateTime>, ArrayView<int>, DateTime>(AutoTimeKernel)(n, t.View, o.View, other); await accelerator.SynchronizeAsync();
            var parts = await o.CopyToHostAsync<int>(); var later = await t.CopyToHostAsync<DateTime>();
            for (int i = 0; i < n; i++)
            {
                if (parts[i] != AutoTime(times[i], other)) throw new Exception($"{times[i]:s}: the kernel gives {parts[i]}, .NET {AutoTime(times[i], other)}");
                if (later[i] != times[i].AddTicks(864000000000L * i)) throw new Exception($"{times[i]:s} and {i} days: the kernel gives {later[i]:s}");
            }
        });
    }
}
