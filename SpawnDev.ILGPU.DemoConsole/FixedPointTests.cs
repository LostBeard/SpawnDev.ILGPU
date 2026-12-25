using System.Globalization;
using System.Numerics;
using ILGPU.Algorithms.FixedPrecision;
using ILGPU.Algorithms.Vectors;
using SpawnDev.UnitTesting;

/// <summary>
/// The fixed-point types on the host: text in both directions, conversions, and the predicates of their vectors. The conversions in kernels are BackendTestBase.FixedPoint.cs.
/// </summary>
public class FixedPointTests
{
    static readonly CultureInfo OwnSigns = MakeOwnSigns();
    static CultureInfo MakeOwnSigns()
    {
        var c = (CultureInfo)CultureInfo.InvariantCulture.Clone();
        c.NumberFormat.NegativeSign = "~"; c.NumberFormat.NumberDecimalSeparator = ","; c.NumberFormat.NumberGroupSeparator = ".";
        return c;
    }

    static void Same<T>(T got, T want, string what) { if (!EqualityComparer<T>.Default.Equals(got, want)) throw new Exception($"{what}: {got}, expected {want}"); }

    static void Fails<TException>(Action action, string what) where TException : Exception
    {
        try { action(); } catch (TException) { return; } catch (Exception e) { throw new Exception($"{what}: {e.GetType().Name} instead of {typeof(TException).Name}"); }
        throw new Exception($"{what}: no {typeof(TException).Name}");
    }

    // new T(raw), the raw value of T and its decimal places, for all seven types
    static void All(IEach each)
    {
        each.Run(r => new FixedInt2DP((int)r), v => v.RawValue, 2, 32); each.Run(r => new FixedInt4DP((int)r), v => v.RawValue, 4, 32); each.Run(r => new FixedInt6DP((int)r), v => v.RawValue, 6, 32);
        each.Run(r => new FixedLong2DP(r), v => v.RawValue, 2, 64); each.Run(r => new FixedLong4DP(r), v => v.RawValue, 4, 64); each.Run(r => new FixedLong6DP(r), v => v.RawValue, 6, 64); each.Run(r => new FixedLong8DP(r), v => v.RawValue, 8, 64);
    }
    interface IEach { void Run<T>(Func<long, T> make, Func<T, long> raw, int places, int bits) where T : struct, INumber<T>, IMinMaxValue<T>; }

    static long[] RawValues(int bits, int places)
    {
        long one = (long)Math.Pow(10, places), min = bits == 32 ? int.MinValue : long.MinValue, max = bits == 32 ? int.MaxValue : long.MaxValue;
        return new[] { 0, 1, -1, 5, -5, one - 1, 1 - one, one, -one, one + 1, -one - 1, one * 21, one * 21 + 7, -one * 21 - 7, one * 12 + one / 10, min, min + 1, max };
    }

    static decimal AsDecimal(long raw, int places) { decimal d = raw; for (int i = 0; i < places; i++) d /= 10; return d; }

    // T.Parse(string) of an INumber<T> is the one for spans, which has no null
    static T ParseText<T>(string text, IFormatProvider provider) where T : IParsable<T> => T.Parse(text, provider);

    sealed class Text : IEach
    {
        public void Run<T>(Func<long, T> make, Func<T, long> raw, int places, int bits) where T : struct, INumber<T>, IMinMaxValue<T>
        {
            foreach (var culture in new[] { CultureInfo.InvariantCulture, OwnSigns })
                foreach (long r in RawValues(bits, places))
                {
                    T value = make(r); string want = AsDecimal(r, places).ToString("F" + places, culture), name = $"{typeof(T).Name} {r}";
                    if (r == 0) want = 0m.ToString("F" + places, culture);
                    Same(value.ToString(null, culture), want, name + " ToString");
                    var buffer = new char[want.Length];
                    Same(value.TryFormat(buffer, out int written, default, culture) && written == want.Length && new string(buffer) == want, true, name + " TryFormat");
                    Same(value.TryFormat(new char[want.Length - 1], out written, default, culture) || written != 0, false, name + " TryFormat, one character too short");
                    Same(string.Create(culture, $"{value}"), want, name + " in a string");
                    Same(raw(T.Parse(want, culture)), r, name + " Parse"); Same(T.TryParse(want.AsSpan(), culture, out T again) && raw(again) == r, true, name + " TryParse");
                }
            var inv = CultureInfo.InvariantCulture; long one = (long)Math.Pow(10, places); string t = typeof(T).Name + " ";
            Same(raw(T.Parse("21", inv)), 21 * one, t + "Parse 21"); Same(raw(T.Parse(" -3.5 ", inv)), -35 * one / 10, t + "Parse -3.5"); Same(raw(T.Parse("-.25", inv)), -25 * one / 100, t + "Parse -.25");
            Same(raw(T.Parse("1,234.5", NumberStyles.Number, inv)), 12345 * one / 10, t + "Parse 1,234.5"); Same(T.TryParse("1.5", NumberStyles.Integer, inv, out _), false, t + "1.5 as an integer");
            string half = "0." + new string('0', places); Same(raw(T.Parse(half + "5", inv)), 0, t + "a midpoint goes to the even neighbour"); Same(raw(T.Parse(half + "51", inv)), 1, t + "more than a midpoint goes up"); Same(raw(T.Parse("-" + half + "6", inv)), -1, t + "rounding a negative number");
            foreach (var wrong in new[] { "", " ", "-", "1.2.3", "1-", "x" }) { Same(T.TryParse(wrong, inv, out _), false, $"{t}TryParse '{wrong}'"); Fails<FormatException>(() => T.Parse(wrong, inv), $"{t}Parse '{wrong}'"); }
            foreach (var big in new[] { "99999999999999999999", "-99999999999999999999", AsDecimal(raw(T.MaxValue), places).ToString(inv) + "9", "1" + new string('0', 40) }) { Same(T.TryParse(big, inv, out _), false, $"{t}TryParse {big}"); Fails<OverflowException>(() => T.Parse(big, inv), $"{t}Parse {big}"); }
            Fails<ArgumentNullException>(() => ParseText<T>(null!, inv), t + "Parse null"); Same(T.TryParse((string?)null, inv, out _), false, t + "TryParse null");
        }
    }

    [TestMethod]
    public Task FixedPoint_TextInBothDirections() { All(new Text()); return Task.CompletedTask; }

    sealed class FromFloatingPoint : IEach
    {
        public void Run<T>(Func<long, T> make, Func<T, long> raw, int places, int bits) where T : struct, INumber<T>, IMinMaxValue<T>
        {
            // every value from -99.99 to 99.99 in steps of 0.01, and close to a step of the type itself
            long one = (long)Math.Pow(10, places);
            for (int i = -9999; i <= 9999; i++)
            {
                long want = i * (one / 100);
                Same(raw(T.CreateTruncating(i / 100.0)), want, $"{typeof(T).Name} from the double {i / 100.0}");
                if (places == 2) Same(raw(T.CreateTruncating(i / 100f)), want, $"{typeof(T).Name} from the float {i / 100f}");
                Same(raw(T.CreateTruncating(i / (double)one)), i, $"{typeof(T).Name} from the double {i / (double)one}");
            }
        }
    }

    [TestMethod]
    public Task FixedPoint_FromFloatingPointIsRounded()
    {
        All(new FromFloatingPoint());
        Same(((FixedInt2DP)5.29).RawValue, 529, "(FixedInt2DP)5.29"); Same(((FixedLong8DP)0.12345678).RawValue, 12345678, "(FixedLong8DP)0.12345678"); Same(((FixedLong8DP)0.12345678m).RawValue, 12345678, "(FixedLong8DP)0.12345678m");
        return Task.CompletedTask;
    }

    sealed class FromIntegers : IEach
    {
        public void Run<T>(Func<long, T> make, Func<T, long> raw, int places, int bits) where T : struct, INumber<T>, IMinMaxValue<T>
        {
            long one = (long)Math.Pow(10, places); string t = typeof(T).Name + " from ";
            Same(raw(T.CreateChecked((sbyte)-21)), -21 * one, t + "sbyte"); Same(raw(T.CreateChecked((byte)21)), 21 * one, t + "byte"); Same(raw(T.CreateChecked((short)-21)), -21 * one, t + "short"); Same(raw(T.CreateChecked((ushort)21)), 21 * one, t + "ushort");
            Same(raw(T.CreateChecked(-21)), -21 * one, t + "int"); Same(raw(T.CreateChecked(21u)), 21 * one, t + "uint"); Same(raw(T.CreateChecked(-21L)), -21 * one, t + "long"); Same(raw(T.CreateChecked(21UL)), 21 * one, t + "ulong");
            Same(raw(T.CreateChecked((Int128)(-21))), -21 * one, t + "Int128"); Same(raw(T.CreateChecked((UInt128)21)), 21 * one, t + "UInt128"); Same(raw(T.CreateChecked((nint)(-21))), -21 * one, t + "nint");
            if (bits == 64) { Same(raw(T.CreateChecked(short.MinValue)), short.MinValue * one, t + "the smallest short"); Same(raw(T.CreateChecked(int.MaxValue)), int.MaxValue * one, t + "the largest int"); }
            Same(int.CreateTruncating(T.CreateChecked(-21)), -21, typeof(T).Name + " to int and back");
            // from the other fixed-point types
            Same(raw(T.CreateChecked(new FixedInt2DP(-150))), -15 * one / 10, t + "FixedInt2DP"); Same(raw(T.CreateChecked(new FixedInt6DP(1500000))), 15 * one / 10, t + "FixedInt6DP"); Same(raw(T.CreateChecked(new FixedLong8DP(-150000000))), -15 * one / 10, t + "FixedLong8DP");
        }
    }

    [TestMethod]
    public Task FixedPoint_FromIntegersAndEachOther()
    {
        All(new FromIntegers());
        Same(((FixedInt2DP)'\u0015').RawValue, 2100, "(FixedInt2DP) of the character 21"); Same(((FixedInt2DP)21).ToString(), new FixedInt2DP(2100).ToString(), "(FixedInt2DP)21");
        return Task.CompletedTask;
    }

    [TestMethod]
    public Task FixedPoint_Vectors()
    {
        FixedInt2DPx2 a = new(new(-150), new(300)), b = new(new(50), new(-200));
        Same(FixedInt2DPx2.Min(a, b), new FixedInt2DPx2(new(-150), new(-200)), "Min"); Same(FixedInt2DPx2.Max(a, b), new FixedInt2DPx2(new(50), new(300)), "Max"); Same(FixedInt2DPx2.Abs(a), new FixedInt2DPx2(new(150), new(300)), "Abs");
        Same(FixedInt2DPx2.IsInteger(a), false, "IsInteger of (-1.50, 3.00)"); Same(FixedInt2DPx2.IsInteger(new(new(100), new(300))), true, "IsInteger of (1.00, 3.00)");
        Same(FixedInt2DPx2.IsOddInteger(new(new(100), new(300))), true, "IsOddInteger of (1.00, 3.00)"); Same(FixedInt2DPx2.IsOddInteger(new(new(200), new(300))), false, "IsOddInteger of (2.00, 3.00)"); Same(FixedInt2DPx2.IsNormal(new(new(0), new(300))), false, "IsNormal of (0.00, 3.00)");
        Same(Int32x2.IsOddInteger(new(1, 3)), true, "IsOddInteger of (1, 3)"); Same(Int32x2.IsOddInteger(new(2, 4)), false, "IsOddInteger of (2, 4)"); Same(Int32x2.IsNormal(new(0, 4)), false, "IsNormal of (0, 4)"); Same(Int32x2.IsNormal(new(-1, 4)), true, "IsNormal of (-1, 4)");
        return Task.CompletedTask;
    }
}
