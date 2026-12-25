// ---------------------------------------------------------------------------------------
//                                        ILGPU
//                           Copyright (c) 2026 ILGPU Project
//                                    www.ilgpu.net
//
// File: DeadCode.cs
//
// This file is part of ILGPU and is distributed under the University of Illinois Open
// Source License. See LICENSE.txt for details.
// ---------------------------------------------------------------------------------------

using ILGPU.Util;
using System;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Reflection;
using System.Runtime.CompilerServices;

namespace ILGPU.Frontend
{
    /// <summary>
    /// Removes code that a kernel cannot have and does not need: the branches of generic
    /// code for other types, and the creation of exceptions.
    /// </summary>
    /// <remarks>
    /// Generic code asks for its type with <c>typeof(T) == typeof(int)</c> or
    /// <c>value is int</c>, above all the generic numbers of .NET
    /// (<c>T.CreateChecked(x)</c>). The answer is known here, as T is. The branches for all
    /// other types are removed before any code is generated for them: they use types that
    /// kernels do not have. An exception, with its text, is an object that no kernel can
    /// create; only the place where it is thrown remains.
    /// </remarks>
    static class DeadCode
    {
        /// <summary>
        /// Replaces type tests by their results, and removes the code that never runs and
        /// the code that creates exceptions.
        /// </summary>
        /// <param name="instructions">The instructions of a method.</param>
        public static void Remove(ImmutableArray<ILInstruction>.Builder instructions)
        {
            if (RemoveTypeTests(instructions) | RemoveTexts(instructions))
                RemoveUnreachableCode(instructions);
            RemoveSpansOfCopies(instructions);
            HashSet<int>? targets = null;
            for (int i = 1; i < instructions.Count; ++i)
            {
                if (instructions[i].InstructionType == ILInstructionType.Throw)
                {
                    targets ??= FindTargets(instructions);
                    RemoveException(instructions, targets, i);
                }
            }
        }

        /// <summary>
        /// Removes the spans that only give the address of the constants of a copy.
        /// </summary>
        /// <remarks>
        /// C# writes <c>stackalloc int[] { 1, 2, 3 }</c> as a copy from the first element of
        /// a constant span. The token of the constants is enough to store them
        /// (<see cref="CodeGenerator"/>), and nothing else uses the span.
        /// </remarks>
        private static void RemoveSpansOfCopies(
            ImmutableArray<ILInstruction>.Builder instructions)
        {
            // ldtoken, call CreateSpan, stloc, ldloca, ldc 0, call get_Item, ldc size, cpblk
            for (int i = 7; i < instructions.Count; ++i)
            {
                if (instructions[i].InstructionType != ILInstructionType.Cpblk ||
                    instructions[i - 7] is not
                    {
                        InstructionType: ILInstructionType.LdToken,
                        Argument: FieldInfo
                    } ||
                    instructions[i - 6].Argument is not MethodInfo
                    {
                        Name: nameof(RuntimeHelpers.CreateSpan)
                    } ||
                    instructions[i - 5].InstructionType != ILInstructionType.Stloc ||
                    instructions[i - 4].InstructionType != ILInstructionType.Ldloca ||
                    !Equals(instructions[i - 5].Argument, instructions[i - 4].Argument) ||
                    instructions[i - 2].Argument is not MethodInfo { Name: "get_Item" })
                {
                    continue;
                }
                for (int j = i - 6; j < i - 1; ++j)
                {
                    instructions[j] =
                        Create(instructions[j], ILInstructionType.Nop, 0, 0);
                }
            }
        }

        /// <summary>
        /// Removes the code that creates the exception of a throw instruction.
        /// </summary>
        private static void RemoveException(
            ImmutableArray<ILInstruction>.Builder instructions,
            HashSet<int> targets,
            int end)
        {
            int start = FindStart(
                instructions,
                targets,
                end,
                instructions[end].PopCount);
            // Something else decides which exception it is
            if (start < 0 || start == end)
                return;
            instructions[end] =
                CreateThrow(instructions[end], FindExceptionType(instructions, end));
            for (int i = start; i < end; ++i)
                instructions[i] = Create(instructions[i], ILInstructionType.Nop, 0, 0);
        }

        /// <summary>
        /// Removes the interpolated strings of exceptions.
        /// </summary>
        /// <remarks>
        /// C# puts such a text together in statements of their own, which can have branches,
        /// before it creates the exception. When every way from there ends with a throw, it
        /// can as well be thrown where the text begins.
        /// </remarks>
        /// <returns>True if a text was removed.</returns>
        private static bool RemoveTexts(ImmutableArray<ILInstruction>.Builder instructions)
        {
            HashSet<int>? targets = null;
            bool[]? returns = null;
            bool removed = false;
            for (int i = 0; i < instructions.Count; ++i)
            {
                if (instructions[i].Argument is not ConstructorInfo constructor ||
                    constructor.DeclaringType != typeof(DefaultInterpolatedStringHandler))
                {
                    continue;
                }
                targets ??= FindTargets(instructions);
                returns ??= FindReturns(instructions);
                int start = returns[i]
                    ? -1
                    : FindStart(instructions, targets, i, instructions[i].PopCount);
                if (start < 0)
                    continue;
                int end = i;
                while (end < instructions.Count &&
                    instructions[end].InstructionType != ILInstructionType.Throw)
                {
                    ++end;
                }
                instructions[start] = CreateThrow(
                    instructions[start],
                    end < instructions.Count
                        ? FindExceptionType(instructions, end)
                        : null);
                removed = true;
            }
            return removed;
        }

        /// <summary>
        /// Returns the type of the exception that is created in front of a throw instruction,
        /// or null if it comes from elsewhere.
        /// </summary>
        private static Type? FindExceptionType(
            ImmutableArray<ILInstruction>.Builder instructions,
            int end) =>
            end > 0 && instructions[end - 1] is
            {
                InstructionType: ILInstructionType.Newobj,
                Argument: MethodBase constructor
            }
                ? constructor.DeclaringType
                : null;

        /// <summary>
        /// Creates a throw instruction that takes nothing from the evaluation stack.
        /// </summary>
        private static ILInstruction CreateThrow(ILInstruction original, Type? type) =>
            Create(original, ILInstructionType.Throw, 0, 0, type);

        /// <summary>
        /// Finds out from which instructions the method can still return.
        /// </summary>
        private static bool[] FindReturns(
            ImmutableArray<ILInstruction>.Builder instructions)
        {
            var indices = FindIndices(instructions);
            var returns = new bool[instructions.Count];
            for (bool changed = true; changed; )
            {
                changed = false;
                for (int i = instructions.Count - 1; i >= 0; --i)
                {
                    if (returns[i])
                        continue;
                    var instruction = instructions[i];
                    if (instruction.Argument is ILInstructionBranchTargets branch)
                    {
                        foreach (int offset in branch.GetTargetOffsets())
                            returns[i] |= returns[indices[offset]];
                    }
                    else
                    {
                        returns[i] = instruction.IsTerminator
                            ? instruction.InstructionType == ILInstructionType.Ret
                            : i + 1 < instructions.Count && returns[i + 1];
                    }
                    changed |= returns[i];
                }
            }
            return returns;
        }

        /// <summary>
        /// Finds the first instruction of the code that pushes the last values onto the
        /// evaluation stack that an instruction takes from it.
        /// </summary>
        /// <returns>Its index, or -1 if they come from several blocks.</returns>
        private static int FindStart(
            ImmutableArray<ILInstruction>.Builder instructions,
            HashSet<int> targets,
            int index,
            int numValues)
        {
            while (numValues > 0)
            {
                if (index < 1 || targets.Contains(instructions[index].Offset))
                    return -1;
                var instruction = instructions[--index];
                if (instruction.IsTerminator)
                    return -1;
                // A dup leaves a second value that is not needed here
                numValues = Math.Max(numValues - instruction.PushCount, 0) +
                    instruction.PopCount;
            }
            return index;
        }

        /// <summary>
        /// Replaces type tests by their results.
        /// </summary>
        /// <returns>True if there was one.</returns>
        private static bool RemoveTypeTests(
            ImmutableArray<ILInstruction>.Builder instructions)
        {
            HashSet<int>? targets = null;
            bool folded = false;
            for (int i = 0; i < instructions.Count; ++i)
            {
                if (!MayStartTest(instructions[i]))
                    continue;
                targets ??= FindTargets(instructions);
                if (TryEvaluate(instructions, targets, i, out int length, out bool result))
                {
                    Replace(instructions, targets, i, length, result);
                    folded = true;
                }
            }
            return folded;
        }

        /// <summary>
        /// Returns true if a test may start with the given instruction.
        /// </summary>
        private static bool MayStartTest(ILInstruction instruction) =>
            instruction.InstructionType == ILInstructionType.LdToken &&
            instruction.Argument is Type ||
            instruction.InstructionType == ILInstructionType.Box ||
            instruction.InstructionType == ILInstructionType.Call &&
            instruction.Argument is MethodInfo method &&
            (IsReferenceTest(method) || IsHardwareTest(method));

        /// <summary>
        /// Returns true for a test whether a type holds references: no type of a kernel does.
        /// </summary>
        private static bool IsReferenceTest(MethodInfo method) =>
            method.DeclaringType == typeof(RuntimeHelpers) &&
            method.Name == nameof(RuntimeHelpers.IsReferenceOrContainsReferences);

        /// <summary>
        /// Returns true for a test whether the processor has certain vector instructions.
        /// </summary>
        private static bool IsHardwareTest(MethodInfo method) =>
            method.IsStatic &&
            (method.Name == "get_IsSupported" || method.Name == "get_IsHardwareAccelerated") &&
            method.ReturnType == typeof(bool) &&
            method.DeclaringType is { } type &&
            type.Assembly == typeof(object).Assembly &&
            (type.Namespace == "System.Numerics" ||
            type.Namespace is { } name &&
            name.StartsWith("System.Runtime.Intrinsics", StringComparison.Ordinal));

        /// <summary>
        /// Collects the offsets of all instructions to which the method jumps. A jump to an
        /// instruction with a prefix leads to the offset of the prefix.
        /// </summary>
        private static HashSet<int> FindTargets(
            ImmutableArray<ILInstruction>.Builder instructions)
        {
            var indices = FindIndices(instructions);
            var targets = new HashSet<int>();
            foreach (var instruction in instructions)
            {
                if (instruction.Argument is ILInstructionBranchTargets branch)
                {
                    foreach (int offset in branch.GetTargetOffsets())
                        targets.Add(instructions[indices[offset]].Offset);
                }
            }
            return targets;
        }

        /// <summary>
        /// Tries to evaluate the test that starts with the given instruction.
        /// </summary>
        private static bool TryEvaluate(
            ImmutableArray<ILInstruction>.Builder instructions,
            HashSet<int> targets,
            int start,
            out int length,
            out bool result)
        {
            result = false;
            length = 1;
            var first = instructions[start];
            if (first.InstructionType == ILInstructionType.Call)
                return true;

            // Returns the instruction at the given distance if nothing jumps to it
            ILInstruction? Next(int distance) =>
                start + distance < instructions.Count &&
                !targets.Contains(instructions[start + distance].Offset) &&
                instructions[start + distance].Flags is ILInstructionFlags.None or
                    ILInstructionFlags.Unsigned
                ? instructions[start + distance]
                : null;
            static bool Calls(ILInstruction? instruction, string name) =>
                instruction is { IsCall: true, Argument: MethodInfo method } &&
                method.DeclaringType == typeof(Type) && method.Name == name;

            if (first.InstructionType == ILInstructionType.LdToken)
            {
                var type = first.GetArgumentAs<Type>();
                if (!Calls(Next(1), nameof(Type.GetTypeFromHandle)))
                    return false;
                length = 3;
                if (Calls(Next(2), "get_IsValueType"))
                    result = type.IsValueType;
                else if (Calls(Next(2), "get_IsEnum"))
                    result = type.IsEnum;
                else if (Calls(Next(2), "get_IsPrimitive"))
                    result = type.IsPrimitive;
                else if (Next(2) is
                    {
                        InstructionType: ILInstructionType.LdToken,
                        Argument: Type other
                    } &&
                    Calls(Next(3), nameof(Type.GetTypeFromHandle)))
                {
                    length = 5;
                    if (Calls(Next(4), "op_Equality"))
                        result = type == other;
                    else if (Calls(Next(4), "op_Inequality"))
                        result = type != other;
                    else
                        return false;
                }
                else
                {
                    return false;
                }
                return true;
            }

            // A boxed value: is it an object of the given type, is it null?
            var boxed = first.GetArgumentAs<Type>();
            if (!boxed.IsValueType || Nullable.GetUnderlyingType(boxed) != null)
                return false;
            bool isObject = true;
            if (Next(1) is
                {
                    InstructionType: ILInstructionType.Isinst,
                    Argument: Type wanted
                })
            {
                isObject = wanted.IsAssignableFrom(boxed);
                length = 2;
            }
            if (Next(length) is { InstructionType: ILInstructionType.Ldnull })
            {
                var compare = Next(length + 1);
                if (compare is { InstructionType: ILInstructionType.Ceq })
                    result = !isObject;
                else if (compare is { InstructionType: ILInstructionType.Cgt })
                    result = isObject;
                else
                    return false;
                length += 2;
                return true;
            }
            result = isObject;
            return Next(length) is
            {
                InstructionType: ILInstructionType.Brtrue or ILInstructionType.Brfalse
            };
        }

        /// <summary>
        /// Replaces a test by its result, together with the branch behind it.
        /// </summary>
        private static void Replace(
            ImmutableArray<ILInstruction>.Builder instructions,
            HashSet<int> targets,
            int start,
            int length,
            bool result)
        {
            // A test of a boxed value takes this value from the stack
            instructions[start] =
                instructions[start].InstructionType == ILInstructionType.Box
                ? Create(instructions[start], ILInstructionType.Pop, 1, 0)
                : Create(instructions[start], ILInstructionType.Nop, 0, 0);
            for (int i = start + 1; i < start + length; ++i)
                instructions[i] = Create(instructions[i], ILInstructionType.Nop, 0, 0);

            int end = start + length;
            if (end < instructions.Count &&
                !targets.Contains(instructions[end].Offset) &&
                instructions[end] is
                {
                    InstructionType: ILInstructionType.Brtrue or ILInstructionType.Brfalse
                } branch)
            {
                instructions[end] = CreateBranch(branch, result);
            }
            else
            {
                // The last instruction of the test loads the result
                int last = end - 1;
                instructions[last] = Create(
                    instructions[last],
                    ILInstructionType.LdI4,
                    0,
                    1,
                    result ? 1 : 0);
                ReplaceBranchOnVariable(instructions, targets, end, result);
            }
        }

        /// <summary>
        /// Debug builds keep the result of a test in a variable and read it back for the
        /// branch: the branch is known as well.
        /// </summary>
        private static void ReplaceBranchOnVariable(
            ImmutableArray<ILInstruction>.Builder instructions,
            HashSet<int> targets,
            int start,
            bool result)
        {
            if (start + 2 >= instructions.Count ||
                instructions[start].InstructionType != ILInstructionType.Stloc ||
                instructions[start + 1].InstructionType != ILInstructionType.Ldloc ||
                !Equals(instructions[start].Argument, instructions[start + 1].Argument))
            {
                return;
            }
            for (int i = start; i < start + 3; ++i)
            {
                if (targets.Contains(instructions[i].Offset))
                    return;
            }
            var branch = instructions[start + 2];
            if (branch.InstructionType != ILInstructionType.Brtrue &&
                branch.InstructionType != ILInstructionType.Brfalse)
            {
                return;
            }
            instructions[start + 1] =
                Create(instructions[start + 1], ILInstructionType.Nop, 0, 0);
            instructions[start + 2] = CreateBranch(branch, result);
        }

        /// <summary>
        /// Creates the unconditional branch that a conditional one is.
        /// </summary>
        private static ILInstruction CreateBranch(ILInstruction branch, bool condition)
        {
            bool taken = condition == (branch.InstructionType == ILInstructionType.Brtrue);
            int target = branch.GetArgumentAs<ILInstructionBranchTargets>()[taken ? 0 : 1];
            return Create(
                branch,
                ILInstructionType.Br,
                0,
                0,
                new ILInstructionBranchTargets(target));
        }

        /// <summary>
        /// Creates an instruction in the place of another one.
        /// </summary>
        private static ILInstruction Create(
            ILInstruction original,
            ILInstructionType type,
            ushort popCount,
            ushort pushCount,
            object? argument = null) =>
            new ILInstruction(
                original.Offset,
                type,
                default,
                popCount,
                pushCount,
                argument,
                original.Location);

        /// <summary>
        /// Removes all instructions that cannot be reached any more.
        /// </summary>
        private static void RemoveUnreachableCode(
            ImmutableArray<ILInstruction>.Builder instructions)
        {
            var indices = FindIndices(instructions);
            var reached = new bool[instructions.Count];
            var toVisit = new Stack<int>();
            toVisit.Push(0);
            while (toVisit.Count > 0)
            {
                for (int i = toVisit.Pop(); i < instructions.Count && !reached[i]; ++i)
                {
                    reached[i] = true;
                    var instruction = instructions[i];
                    if (!instruction.IsTerminator)
                        continue;
                    if (instruction.Argument is ILInstructionBranchTargets branch)
                    {
                        foreach (int offset in branch.GetTargetOffsets())
                            toVisit.Push(indices[offset]);
                    }
                    break;
                }
            }

            for (int i = 0; i < instructions.Count; ++i)
            {
                if (!reached[i])
                    instructions[i] = Create(instructions[i], ILInstructionType.Nop, 0, 0);
            }
        }

        /// <summary>
        /// Returns the index of the instruction at each offset.
        /// </summary>
        private static Dictionary<int, int> FindIndices(
            ImmutableArray<ILInstruction>.Builder instructions)
        {
            var mapping = new OffsetMapping(new Dictionary<int, int>());
            for (int i = 0; i < instructions.Count; ++i)
            {
                mapping.Index = i;
                instructions[i].ForEachOffset(mapping);
            }
            return mapping.Indices;
        }

        /// <summary>
        /// Maps the offsets of instructions, including their prefixes, to their indices.
        /// </summary>
        private struct OffsetMapping : IILInstructionOffsetOperation
        {
            public OffsetMapping(Dictionary<int, int> indices)
            {
                Indices = indices;
                Index = 0;
            }

            /// <summary>
            /// The index of each offset.
            /// </summary>
            public Dictionary<int, int> Indices { get; }

            /// <summary>
            /// The index of the current instruction.
            /// </summary>
            public int Index { get; set; }

            /// <summary>
            /// Adds an offset of the current instruction.
            /// </summary>
            public readonly void Apply(ILInstruction instruction, int offset) =>
                Indices[offset] = Index;
        }
    }
}
