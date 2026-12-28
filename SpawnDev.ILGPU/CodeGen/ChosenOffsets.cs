using ILGPU;
using ILGPU.IR;
using ILGPU.IR.Types;
using ILGPU.IR.Values;
using System.Collections.Generic;

namespace SpawnDev.ILGPU.CodeGen;

/// <summary>
/// Finds the choices between constants that become an index into a local array: the constants NVIDIA's driver must not know.
/// </summary>
/// <remarks>
/// Two arrays that a kernel chooses between are the halves of one array in WGSL (<see cref="global::ILGPU.IR.Transformations.MergeChosenArrays"/>), and the
/// choice is one between two numbers, <c>select(0, 4, c)</c>. NVIDIA's driver (32.0.16.2114, RTX 4070, Direct3D 12 with DXC) computes wrong numbers
/// when a loop writes one half and reads the other and they change places. The same DXC output is right on Microsoft's WARP. Measured in December 2026
/// with random loops of that kind against the same in JavaScript: 218 of 240 wrong with a choice before the loop, 41 of 240 with a flag that turns in
/// the loop, none when the shader compilers do not know the constant other than 0. A kernel that keeps two halves in one array itself is the same.
/// </remarks>
internal static class ChosenOffsets
{
    /// <summary>True if <paramref name="choice"/> has a number other than 0 to choose from, and an element of a local array depends on it.</summary>
    public static bool IsOffset(Predicate choice) =>
        IsInteger(choice) && (IsNumber(choice.TrueValue) || IsNumber(choice.FalseValue)) && ReachesLocalIndex(choice);

    /// <summary>
    /// True if <paramref name="choice"/> gets two different constants, and an element of a local array depends on it. A counter has one, its start,
    /// and keeps it: compilers unroll loops with it.
    /// </summary>
    public static bool IsOffset(PhiValue choice)
    {
        if (!IsInteger(choice))
            return false;
        long? first = null;
        for (int i = 0, e = choice.Count; i < e; ++i)
        {
            if (choice[i].Resolve() is not PrimitiveValue constant || first == constant.RawValue)
                continue;
            if (first is not null)
                return ReachesLocalIndex(choice);
            first = constant.RawValue;
        }
        return false;
    }

    /// <summary>True for a constant other than 0.</summary>
    public static bool IsNumber(Value value) => value.Resolve() is PrimitiveValue { RawValue: not 0 };

    private static bool IsInteger(Value value) => value.BasicValueType is BasicValueType.Int32 or BasicValueType.Int64;

    private static bool ReachesLocalIndex(Value value)
    {
        var seen = new HashSet<Value> { value };
        var work = new Stack<Value>();
        work.Push(value);
        while (work.Count > 0)
        {
            var current = work.Pop();
            foreach (var use in current.Uses)
            {
                var user = use.Resolve();
                switch (user)
                {
                    case LoadArrayElementAddress:
                        return true;
                    case LoadElementAddress address when IsLocal(address.Source):
                        return true;
                    case SubViewValue view when IsLocal(view.Source):
                        return true;
                    case Predicate choice when choice.Condition.Resolve() == current:
                        break;
                    case BinaryArithmeticValue or TernaryArithmeticValue or ConvertValue or PhiValue or Predicate:
                        if (seen.Add(user))
                            work.Push(user);
                        break;
                }
            }
        }
        return false;
    }

    private static bool IsLocal(Value source) => source.Type is AddressSpaceType { AddressSpace: MemoryAddressSpace.Local };
}
