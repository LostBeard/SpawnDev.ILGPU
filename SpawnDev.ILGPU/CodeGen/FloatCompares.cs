using ILGPU;
using ILGPU.IR;
using ILGPU.IR.Values;
using ILGPU.Util;
using System.Linq;

namespace SpawnDev.ILGPU.CodeGen;

/// <summary>
/// Comparisons of two <c>float</c> or <c>Half</c> values in WGSL and GLSL, right for NaN.
/// </summary>
/// <remarks>
/// The languages' own operators are not enough. The IR negates <c>a &lt; b</c> to <c>a &gt;= b</c> "or one is NaN", and shader compilers may assume
/// that there is no NaN, or compare the bits of two (<c>NaN == NaN</c>). So the bits are looked at first.
/// </remarks>
internal static class FloatCompares
{
    /// <summary>
    /// The comparison with the checks it needs, or null if the language's own operator does.
    /// </summary>
    /// <param name="value">The comparison.</param>
    /// <param name="left">The left operand as text.</param>
    /// <param name="right">The right operand as text.</param>
    /// <param name="leftIsNaN">The check whether the left operand is NaN.</param>
    /// <param name="rightIsNaN">The check whether the right operand is NaN.</param>
    /// <param name="op">The language's operator.</param>
    /// <param name="or">
    /// <c>|</c> where the language has it for bools (WGSL), else <c>||</c>. The operands are values that are there already, so there is nothing to
    /// skip, and a compiler can make a branch of each <c>||</c>: with 42 of them in a kernel of SpawnDev.ILGPU.ML, Chrome's software adapter
    /// (SwiftShader) did not come to an end; with <c>|</c> it took half a second.
    /// </param>
    public static string? Write(CompareValue value, string left, string right, string leftIsNaN, string rightIsNaN, string op, string or)
    {
        bool isEqual = value.Kind == CompareKind.Equal;
        if (!isEqual && value.Kind != CompareKind.NotEqual && !value.IsUnsignedOrUnordered)
            return null;

        var checks = new[] { CanBeNaN(value.Left) ? leftIsNaN : null, CanBeNaN(value.Right) ? rightIsNaN : null }
            .Where(check => check != null).Distinct().ToArray();
        if (checks.Length == 0)
            return null;

        string isNaN = string.Join($" {or} ", checks);
        return isEqual
            ? $"(!({isNaN}) {(or == "|" ? "&" : "&&")} ({left} == {right}))"
            : $"({isNaN} {or} ({left} {op} {right}))";
    }

    /// <summary>False for constants other than NaN, and for integers that were converted.</summary>
    private static bool CanBeNaN(Value value) => value.Resolve() switch
    {
        PrimitiveValue { BasicValueType: BasicValueType.Float32 } constant => float.IsNaN(constant.Float32Value),
        PrimitiveValue { BasicValueType: BasicValueType.Float16 } constant => global::ILGPU.Half.IsNaN(constant.Float16Value),
        ConvertValue convert => !convert.Value.BasicValueType.IsInt(),
        _ => true
    };
}
