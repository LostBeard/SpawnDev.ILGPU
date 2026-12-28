using ILGPU.IR;
using ILGPU.IR.Analyses;
using ILGPU.IR.Analyses.ControlFlowDirection;
using ILGPU.IR.Analyses.TraversalOrders;
using ILGPU.IR.Values;
using System.Collections.Generic;

namespace SpawnDev.ILGPU.CodeGen;

/// <summary>
/// Finds the variables of a loop whose constant start value Direct3D's old shader compiler (FXC) must not know.
/// </summary>
/// <remarks>
/// FXC compiles <c>same = 1; for (...) if (a != b) same = 0;</c> as if the loop never changed <c>same</c>, and removes the loop. It takes
/// <c>same = a == b ? same : 0</c> for <c>same &amp; mask</c>, and gets that wrong if the start value is a constant other than 0. WebGL on
/// Windows always goes through FXC, WebGPU only with old graphics drivers. Measured with random loops, compared with the same in JavaScript
/// (Chrome's D3D11, December 2026): 803 of 8,000 were wrong, and none with the start values hidden that are found here. With hidden zeros in the
/// loop instead some still were. Counters keep their start value: compilers use it to unroll loops, and none was wrong.
/// A choice between constants is known, too: NVIDIA's driver gets loops wrong that start with one (WebGPU, two local arrays that change places,
/// <c>x = c ? a : b</c> before the loop; December 2026).
/// </remarks>
internal static class LoopStarts
{
    /// <summary>
    /// True if <paramref name="start"/>, the value of <paramref name="phi"/> on the edge from <paramref name="source"/>, is a constant that
    /// enters a loop there and is to be hidden.
    /// </summary>
    /// <param name="loops">The loops of the method.</param>
    /// <param name="phi">The variable.</param>
    /// <param name="start">Its value on this edge.</param>
    /// <param name="source">The block the edge comes from.</param>
    public static bool Hides(Loops<ReversePostOrder, Forwards> loops, PhiValue phi, Value start, BasicBlock source)
    {
        if (!IsKnown(phi, start))
            return false;
        foreach (var loop in loops)
        {
            if (loop.Contains(source))
                continue;
            foreach (var header in loop.Headers)
                if (header == phi.BasicBlock && !IsCounter(phi, loop))
                    return true;
        }
        return false;
    }

    /// <summary>True if <paramref name="start"/> is a constant other than 0: only then is <see cref="Hides"/> worth asking.</summary>
    public static bool IsKnown(PhiValue phi, Value start) =>
        phi.Type is global::ILGPU.IR.Types.PrimitiveType && !IsZero(start) && IsConstant(start, 4);

    /// <summary>A constant, something a compiler makes one of (<c>MathF.Sqrt(4f)</c>), or a choice between constants.</summary>
    private static bool IsConstant(Value value, int depth)
    {
        value = value.Resolve();
        if (value is PrimitiveValue)
            return true;
        if (depth == 0)
            return false;
        if (value is Predicate choice)
            return IsConstant(choice.TrueValue, depth - 1) && IsConstant(choice.FalseValue, depth - 1);
        if (value is not (UnaryArithmeticValue or BinaryArithmeticValue or TernaryArithmeticValue or ConvertValue or CompareValue or PhiValue))
            return false;
        foreach (var operand in value.Nodes)
            if (!IsConstant(operand, depth - 1))
                return false;
        return true;
    }

    private static bool IsZero(Value value) => value.Resolve() is PrimitiveValue { RawValue: 0 };

    /// <summary>
    /// True if <paramref name="loop"/> only counts <paramref name="phi"/>, or leaves it as it is: every value it gets is the variable itself,
    /// or that and a constant (<c>i + 1</c>, <c>i &lt;&lt; 1</c>).
    /// </summary>
    private static bool IsCounter(PhiValue phi, Loops<ReversePostOrder, Forwards>.Node loop)
    {
        var same = new HashSet<Value> { phi };
        var steps = new List<Value>();
        var work = new Stack<Value>();
        for (int i = 0, e = phi.Count; i < e; ++i)
            if (loop.Contains(phi.Sources[i]))
                work.Push(phi[i].Resolve());
        while (work.Count > 0)
        {
            var value = work.Pop();
            switch (value)
            {
                case PhiValue other when loop.Contains(other.BasicBlock):
                    if (!same.Add(other))
                        break;
                    for (int i = 0, e = other.Count; i < e; ++i)
                        work.Push(other[i].Resolve());
                    break;
                case Predicate choice:
                    if (!same.Add(choice))
                        break;
                    work.Push(choice.TrueValue.Resolve());
                    work.Push(choice.FalseValue.Resolve());
                    break;
                case BinaryArithmeticValue step when Counted(step) is { } counted:
                    steps.Add(counted);
                    break;
                default:
                    return false;
            }
        }
        foreach (var counted in steps)
        {
            var value = counted;
            while (!same.Contains(value))
            {
                if (value is not BinaryArithmeticValue step || Counted(step) is not { } next)
                    return false;
                value = next;
            }
        }
        return true;
    }

    /// <summary>What <paramref name="step"/> counts: <c>i</c> of <c>i + 1</c>, <c>i - 1</c>, <c>i * 2</c>, <c>i / 2</c>, <c>i &lt;&lt; 1</c>, ...</summary>
    private static Value? Counted(BinaryArithmeticValue step)
    {
        if (step.Kind is not (BinaryArithmeticKind.Add or BinaryArithmeticKind.Sub or BinaryArithmeticKind.Mul or BinaryArithmeticKind.Div
            or BinaryArithmeticKind.Shl or BinaryArithmeticKind.Shr))
            return null;
        if (step.Right.Resolve() is PrimitiveValue)
            return step.Left.Resolve();
        return step.Left.Resolve() is PrimitiveValue ? step.Right.Resolve() : null;
    }
}
