using System;
using System.Linq;
using ILGPU.IR;
using ILGPU.IR.Analyses;
using ILGPU.IR.Analyses.ControlFlowDirection;
using ILGPU.IR.Analyses.TraversalOrders;
using ILGPU.IR.Values;

namespace SpawnDev.ILGPU.CodeGen;

/// <summary>
/// Managed arrays created in a kernel (<c>new T[..]</c>) for the backends that keep them as arrays of the shader language
/// (WGSL, GLSL). The other backends lower them to memory (<c>LowerArrays</c>), which defines what is computed here: row-major
/// elements, constant lengths, and every element at its default value each time the array is created.
/// </summary>
internal sealed class LocalArrays
{
    private Loops<ReversePostOrder, Forwards>? loops;
    private Method? loopsMethod;

    /// <summary>The length of each dimension.</summary>
    /// <exception cref="NotSupportedException">A length is not a compile-time constant.</exception>
    public static int[] Dimensions(NewArray array)
    {
        var dimensions = new int[array.Count];
        for (int i = 0; i < dimensions.Length; i++)
        {
            // a length that is not constant was skipped until 2026-12-22: the shader got an array of one element
            if (array[i].Resolve() is not PrimitiveValue { Int32Value: >= 0 } length)
                throw new NotSupportedException(
                    $"The length of an array created in a kernel has to be a compile-time constant (dimension {i}: {array[i].Resolve()}).");
            dimensions[i] = length.Int32Value;
        }
        return dimensions;
    }

    /// <summary>The number of elements to declare: at least 1, the shader languages have no empty arrays.</summary>
    public static int DeclaredLength(NewArray array) =>
        Math.Max(1, Dimensions(array).Aggregate(1, (count, length) => checked(count * length)));

    /// <summary>The value of <c>array.Length</c> or <c>array.GetLength(constant)</c>.</summary>
    /// <exception cref="NotSupportedException">The array or the dimension is not known at compile time.</exception>
    public static int Length(GetArrayLength value)
    {
        var dimensions = Dimensions(Source(value.ArrayValue));
        if (value.IsFullLength)
            return dimensions.Aggregate(1, (count, length) => checked(count * length));
        if (value.Dimension.Resolve() is not PrimitiveValue dimension || (uint)dimension.Int32Value >= (uint)dimensions.Length)
            throw new NotSupportedException(
                $"GetLength of an array created in a kernel needs a constant dimension of the array ({value.Dimension.Resolve()}).");
        return dimensions[dimension.Int32Value];
    }

    /// <summary>
    /// The index of an element in the declared array: <c>(x * height + y) * depth + z</c>. Until 2026-12-22 only the first
    /// index was used, so all elements of a row were the same element.
    /// </summary>
    /// <param name="value">The element address.</param>
    /// <param name="variable">Returns the shader variable of an index.</param>
    public static string Index(LoadArrayElementAddress value, Func<Value, string> variable)
    {
        var indices = value.Dimensions;
        string index = variable(indices[0].Resolve());
        if (indices.Length == 1) return index;
        var dimensions = Dimensions(Source(value.ArrayValue));
        for (int i = 1; i < indices.Length; i++)
            index = $"({index} * {dimensions[i]} + {variable(indices[i].Resolve())})";
        return index;
    }

    /// <summary>
    /// True when the array is created in a loop. Declared once at function scope, it needs an explicit reset there: it kept what
    /// the last pass had written.
    /// </summary>
    public bool IsCreatedInLoop(NewArray value)
    {
        var block = value.BasicBlock;
        if (loops is null || loopsMethod != block.Method)
        {
            loops = block.Method.Blocks.CreateCFG().CreateLoops();
            loopsMethod = block.Method;
        }
        foreach (var loop in loops)
            if (loop.Contains(block)) return true;
        return false;
    }

    private static NewArray Source(ValueReference array) =>
        array.Resolve() as NewArray ?? throw new NotSupportedException(
            $"An array that is not known at compile time is only supported with one dimension and without its length ({array.Resolve()}).");
}
